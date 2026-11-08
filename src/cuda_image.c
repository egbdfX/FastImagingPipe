/* Includes */
#include <stdio.h>


/**
 * CUDA defines enumerator values beyond the range of int, which is invalid
 * under ISO C older than C23.
 *
 * Because these headers cannot be changed, reduce the noise by silencing the
 * warning when feasible under GCC 4.6+, or Clang 3+. This can be done by
 * creating a temporary context where the -Wpedantic diagnostic is ignored,
 * #include'ing cuda.h, then destroying this context.
 */

#if __GNUC__ > 4 || (__GNUC__ == 4 && __GNUC_MINOR__ >= 6) || \
    __clang_major__ >= 3
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#endif

#include <cuda.h>

#if __GNUC__ > 4 || (__GNUC__ == 4 && __GNUC_MINOR__ >= 6) || \
    __clang_major__ >= 3
#pragma GCC diagnostic pop
#endif

#include <cuda_runtime.h>
#include <device_types.h>
#include <cufft.h>

#include "fip/cuda_kernels.h"
#include "fip/cuda_image.h"



/* Enums */



/* Structure Definitions */
struct fip_image_cuda_state{
    /**
     * Basic Parameters
     */

    struct{
        int    verbose;
        size_t num_baselines;
        size_t image_size;
        float  cell_size;
        size_t grid_size;
        int    big_endian;
    } param;


    /**
     * CUDA Device Management
     */

    struct{
        int   ordinal;   // Likely 0, may be something else on multi-GPU machines.
        struct cudaDeviceProp props; // Device properties for device with selected ordinal.
        char  name[256]; // Device name
        char  uuid[48];  // Device UUID. Format:
                         // "GPU-<8 hex>-<4 hex>-<4 hex>-<4 hex>-<12 hex>"
        char  pci [16];  // Device PCI address. Format: "DDDD:BB:DD.F", with
                         // domain not rendered if zero.
    } device;


    /**
     * CUDA Kernel Launch Configurations
     *
     * There are at least four typical launch configurations:
     *
     *   NAME            #THRD  #BLOCK                             SHMEM
     *   "s" (Square):   32x32, ~image_size/32 x ~image_size/32
     *   "k" (Convolve): 1024,  ~(image_size/2+1)/1024
     *   "g" (Gridding): 1024,  ~num_baselines/1024
     */

    struct{
        dim3   Ts, Bs;
        dim3   Tk, Bk;
        dim3   Tg, Bg;
    } launch;


    /**
     * Ring Buffer Management
     *
     *   # vis_bin_pinned
     *       - Shape:    (depth=2, 2+2|3, num_baselines)
     *       - Depth:    Double-buffered.
     *       - Dtype:    cuComplex + float[2|3]
     *       - Stride:   num_baselines
     *       - Location: CPU host memory. Pinned.
     *       - Content:
     *         - num_baselines complex single-precision values, followed by
     *         - num_baselines*2 (or *3) corresponding single-precision coordinates.
     *         - Total: 4 or 5 * num_baselines single-precision floats.
     *
     *   # vis_bin_gpu
     *       - Shape:    (depth=2, 2+2, num_baselines)
     *       - Depth:    Double-buffered.
     *       - Dtype:    cuComplex + float[2|3]
     *       - Stride:   >= num_baselines
     *       - Location: GPU memory.
     *       - Content:  Identical to "vis_bin_pinned".
     *       - For simplicity, keep same depth for vis_bin_{pinned,gpu} and transform_pinned.
     *
     *   # transform_pinned
     *       - Shape:    (depth=2, 3, 3)
     *       - Depth:    Double-buffered.
     *       - Dtype:    float
     *       - Stride:   3*3
     *       - Location: CPU host memory. Pinned.
     *       - Content:
     *         - 3x3 transform matrix.
     *         - Total: 9 single-precision floats.
     *       - Designed for single cudaMemcpyAsync(H->D) to copy all data to GPU.
     *
     *   # transform_gpu
     *       - Shape:    (depth=8, 3, 3)
     *       - Depth:    Octuple-buffered.
     *       - Dtype:    float
     *       - Stride:   16 (next NAPOT >= 3*3), 64 bytes precisely.
     *       - Location: GPU memory.
     *       - Content:  Identical to "transform_pinned".
     *       - Because transform_gpu is required for more than just the first stage
     *         of processing, gridding (it is also required at the interpolation stage),
     *         transform_gpu must be retained longer than either vis_bin_gpu or
     *         transform_pinned, and deserves its own ring. Because it is anyways
     *         fairly small, even a deep 8-entry ring, dedicating 64 bytes per 3x3
     *         transform matrix, is not particularly onerous (512 bytes).
     *       - Depth must be at least +2 greater than vis_bin.
     *
     *   # grid_gpu
     *       - Shape:    (depth=3, grid_size, grid_size)
     *       - Depth:    Double-buffered (2) or Triple-buffered (3).
     *         - Triple-buffered requires more memory but can overlap computation
     *           with both gridding and interpolation if necessary.
     *         - [FUTURE]: Double-buffered is lighter but requires deciding if cuFFT
     *                     should be done on the gridding or interpolation streams.
     *       - Dtype:    cuComplex
     *       - Stride:   >= grid_size
     *       - Location: GPU memory.
     *       - Content:
     *         - grid_size x grid_size complex single-precision floats.
     *
     *   # image_gpu
     *       - Shape (depth=4, image_size, image_size)
     *       - Depth: >= 4.
     *         - The tLISI kernel requires 3 consecutive snapshots.
     *         - An in-flight interpolation kernel will be writing to a fourth.
     *       - Dtype:    float
     *       - Stride:   >= image_size
     *       - Location: GPU memory.
     *       - Content:
     *         - image_size x image_size single-precision floats.
     *
     *   # result_gpu
     *       - Shape (depth=2, unit_num, unit_num)
     *       - Depth: Double-buffered.
     *       - Dtype:    float
     *       - Stride:   >= unit_num
     *       - Location: GPU memory.
     *       - Content:
     *         - unit_num x unit_num single-precision floats.
     *
     *   # result_pinned
     *       - Shape (depth=2, unit_num, unit_num)
     *       - Depth: Double-buffered.
     *       - Dtype:    float
     *       - Stride:   unit_num
     *       - Location: CPU host memory. Pinned.
     *       - Identical to "result_gpu".
     *       - For simplicity, keep same depth for result_{pinned,gpu}.
     */

    struct{
        struct{
            size_t  vis_bin;       // % 1
            size_t  transform_gpu; // % 8
            size_t  grid;          // % 1
            size_t  image;         // % 1
            size_t  result;        // % 1
        } depth, stride;

        void*       vis_bin_pinned;
        void*       vis_bin_gpu;
        void*       transform_pinned;
        void*       transform_gpu;
        void*       grid_gpu;
        void*       image_gpu;
        void*       image_pinned;
    } ring;

    struct{
        struct{
            void*   ptr;
            size_t  sz;
        } cufft;

        void*       conv_corr_kernel;
    } wrkspc;
};




/* Utility functions */

/**
 * @brief Ceiling Divide.
 *
 * Perform a/b, rounding up.
 *
 * @param [in]  a  Dividend.
 * @param [in]  b  Divisor. Undefined behaviour if 0.
 * @return Quotient, rounded up to nearest integer.
 */

static size_t        ceiling_divide(size_t a, size_t b) {
    size_t q =  a/b;
    return q + (a > q*b);
}



/* FIP CUDA pipeline functions */

int                  fip_image_cuda_alloc                    (fip_image_cuda_state**   pipe_ptr,
                                                              const int                verbose,
                                                              const int                gpu_ordinal,
                                                              const size_t             num_baselines,
                                                              const size_t             image_size,
                                                              const float              cell_size,
                                                              const int                big_endian){
    fip_image_cuda_state* pipe;

    if(!pipe_ptr || !(*pipe_ptr = pipe = calloc(1, sizeof(*pipe))))
        return -1;

    pipe->param.verbose       = verbose;
    pipe->device.ordinal      = gpu_ordinal;
    pipe->param.num_baselines = num_baselines;
    pipe->param.grid_size     = (image_size*3+1)/2; // * 1.5, rounding up;
    pipe->param.image_size    = image_size;
    pipe->param.cell_size     = cell_size;
    pipe->param.big_endian    = big_endian;

    return 0;
}

void                 fip_image_cuda_free                     (fip_image_cuda_state*     pipe){
    free(pipe);
}

void                 fip_image_cuda_clear                    (fip_image_cuda_state**    pipe_ptr){
    if(pipe_ptr){
        fip_image_cuda_free(*pipe_ptr);
        *pipe_ptr = NULL;
    }
}

static cudaError_t   fip_image_cuda_select_device            (fip_image_cuda_state*     pipe){
    cudaError_t cudaError;

    if((cudaError = cudaSetDevice(pipe->device.ordinal))){
        fprintf(stderr, "Cannot set CUDA device: %s (%d)\n",
                cudaGetErrorString(cudaError),
                (int)cudaError);
        return cudaError;
    }

    if((cudaError = cudaGetDeviceProperties(&pipe->device.props,
                                             pipe->device.ordinal))){
        fprintf(stderr, "Cannot get the properties of CUDA device with ordinal %d: %s (%d)\n",
                        (int)pipe->device.ordinal,
                        cudaGetErrorString(cudaError),
                        (int)cudaError);
        return cudaError;
    }else{
        if(pipe->device.props.pciDomainID != 0){
            snprintf(pipe->device.pci, sizeof(pipe->device.pci),
                     "%04x:%02x:%02x.0",
                     pipe->device.props.pciDomainID,
                     pipe->device.props.pciBusID,
                     pipe->device.props.pciDeviceID);
        }else{
            snprintf(pipe->device.pci, sizeof(pipe->device.pci),
                     "%02x:%02x.0",
                     pipe->device.props.pciBusID,
                     pipe->device.props.pciDeviceID);
        }
        snprintf(pipe->device.name, sizeof(pipe->device.name), "%s",
                 pipe->device.props.name);
        snprintf(pipe->device.uuid, sizeof(pipe->device.uuid),
                 "GPU-%02hhx%02hhx%02hhx%02hhx-%02hhx%02hhx-%02hhx%02hhx-"
                     "%02hhx%02hhx-%02hhx%02hhx%02hhx%02hhx%02hhx%02hhx",
                 pipe->device.props.uuid.bytes[ 0], pipe->device.props.uuid.bytes[ 1],
                 pipe->device.props.uuid.bytes[ 2], pipe->device.props.uuid.bytes[ 3],
                 pipe->device.props.uuid.bytes[ 4], pipe->device.props.uuid.bytes[ 5],
                 pipe->device.props.uuid.bytes[ 6], pipe->device.props.uuid.bytes[ 7],
                 pipe->device.props.uuid.bytes[ 8], pipe->device.props.uuid.bytes[ 9],
                 pipe->device.props.uuid.bytes[10], pipe->device.props.uuid.bytes[11],
                 pipe->device.props.uuid.bytes[12], pipe->device.props.uuid.bytes[13],
                 pipe->device.props.uuid.bytes[14], pipe->device.props.uuid.bytes[15]);
    }

    if(pipe->device.props.maxThreadsPerBlock < 1024){
        fprintf(stderr, "Selected CUDA device supports fewer than 1024 threads/block! (%d)\n",
                        pipe->device.props.maxThreadsPerBlock);
        return cudaErrorInvalidValue;
    }

    if(pipe->param.verbose >= 10){
        printf("Selected GPU %d: %s (UUID: %s, PCIe %s)\n",
               pipe->device.ordinal,
               pipe->device.name,
               pipe->device.uuid,
               pipe->device.pci);
    }

    return cudaSuccess;
}

static cudaError_t   fip_image_cuda_plan_mem                 (fip_image_cuda_state*     pipe){
    cudaError_t cudaError;
    size_t      memfree=0, memtotal=0, memest=0;

    pipe->ring.depth.vis_bin       = 1;
    pipe->ring.depth.transform_gpu = 1;
    pipe->ring.depth.grid          = 1;
    pipe->ring.depth.image         = 1;
    pipe->ring.depth.result        = 1;

    if((cudaError = cudaMemGetInfo(&memfree, &memtotal))){
        fprintf(stderr, "Cannot query free memory on selected device! %s (%d)\n",
                        cudaGetErrorString(cudaError), (int)cudaError);
        fflush (stderr);
        return cudaError;
    }

    memest = pipe->ring.depth.vis_bin       * pipe->param.num_baselines     * sizeof(cuComplex) +  /* Visibilities */
             pipe->ring.depth.vis_bin       * pipe->param.num_baselines * 2 * sizeof(float)     +  /* Coordinates */
             pipe->ring.depth.transform_gpu * 3                         * 3 * sizeof(float)     +  /* Transform */
             pipe->ring.depth.grid          * pipe->param.grid_size     *
                                              pipe->param.grid_size     *     sizeof(cuComplex) +  /* Grid */
             pipe->ring.depth.image         * pipe->param.image_size    *
                                              pipe->param.image_size    *     sizeof(float);       /* Image */

    if(memest > memtotal){
        fprintf(stderr, "GPU %d (%s) too small!\n"
                        "A minimum %zu bytes of memory are required, but device only has %zu bytes of memory total!\n",
                        pipe->device.ordinal,
                        pipe->device.name,
                        memest,
                        memtotal);
        fflush (stderr);
        return cudaErrorMemoryAllocation;
    }

    if(memest > memfree){
        fprintf(stderr, "Insufficient free memory on GPU %d (%s)!\n"
                        "A minimum %zu bytes of memory are required, but only %zu bytes of memory free!\n"
                        "Is another application using the GPU?\n",
                        pipe->device.ordinal,
                        pipe->device.name,
                        memest,
                        memfree);
        fflush (stderr);
        return cudaErrorMemoryAllocation;
    }

    return cudaSuccess;
}

static cudaError_t   fip_image_cuda_plan_launch              (fip_image_cuda_state*     pipe){
    /**
     * There are at least four typical CUDA kernel launch configurations:
     *
     *   NAME            #THRD  #BLOCK                             SHMEM
     *   "s" (Square):   32x32, ~image_size/32 x ~image_size/32
     *   "k" (Convolve): 1024,  ~(image_size/2+1)/1024
     *   "g" (Gridding): 1024,  ~num_baselines/1024
     *   "t" (TLISI):    1024,   unit_num*unit_num                 3*1024 floats
     *
     * Abbreviate them and centralize their calculations here.
     */

    pipe->launch.Ts.x = 32;
    pipe->launch.Ts.y = 32;
    pipe->launch.Ts.z = 1;
    pipe->launch.Bs.x = (unsigned)ceiling_divide(pipe->param.image_size,     pipe->launch.Ts.x);
    pipe->launch.Bs.y = (unsigned)ceiling_divide(pipe->param.image_size,     pipe->launch.Ts.y);
    pipe->launch.Bs.z = 1;

    pipe->launch.Tk.x = 1024;
    pipe->launch.Tk.y = 1;
    pipe->launch.Tk.z = 1;
    pipe->launch.Bk.x = (unsigned)ceiling_divide(pipe->param.image_size/2+1, pipe->launch.Tk.x);
    pipe->launch.Bk.y = 1;
    pipe->launch.Bk.z = 1;

    pipe->launch.Tg.x = 1024;
    pipe->launch.Tg.y = 1;
    pipe->launch.Tg.z = 1;
    pipe->launch.Bg.x = (unsigned)ceiling_divide(pipe->param.num_baselines,  pipe->launch.Tg.x);
    pipe->launch.Bg.y = 1;
    pipe->launch.Bg.z = 1;

    return cudaSuccess;
}

static cufftResult   fip_image_cuda_plan_fft                 (fip_image_cuda_state*     pipe,
                                                              cufftHandle*              plan){
    cufftResult cufftError;

    /**
     * cuFFT Advanced Data Layout (ADL) Parameters.
     *
     * These are not cited where they should be [1], but quoting [2]:
     *
     *     Advanced parameters are defined in units of the relevant data type
     *     (cufftReal, cufftDoubleReal, cufftComplex, or cufftDoubleComplex).
     *
     *     Advanced layout can be perceived as an additional layer of abstraction
     *     above the access to input/output data arrays. An element of coordinates
     *     [z][y][x] in signal number b in the batch will be associated with the
     *     following addresses in the memory:
     *
     *         1D
     *              input [b * idist + x * istride]
     *              output[b * odist + x * ostride]
     *
     *         2D
     *              input [b * idist +  (x * inembed[1] + y) * istride]
     *              output[b * odist +  (x * onembed[1] + y) * ostride]
     *
     *         3D
     *              input [b * idist + ((x * inembed[1] + y) * inembed[2] + z) * istride]
     *              output[b * odist + ((x * onembed[1] + y) * onembed[2] + z) * ostride]
     *
     *
     * [1]: https://docs.nvidia.com/cuda/cufft/index.html#c.cufftPlanMany
     * [2]: https://docs.nvidia.com/cuda/cufft/index.html#advanced-data-layout
     */

    int n[2]       = {(int)pipe->param.grid_size,
                      (int)pipe->param.grid_size};
    int strides[2] = {0,
                      (int)pipe->ring.stride.grid};

    if((cufftError = cufftCreate(plan))){
        fprintf(stderr, "Cannot create cuFFT plan! (%d)\n", (int)cufftError);
        return cufftError;
    }
    if((cufftError = cufftSetStream(*plan, cudaStreamDefault))){
        fprintf(stderr, "Cannot assign stream to cuFFT plan! (%d)\n", (int)cufftError);
        return cufftError;
    }
    if((cufftError = cufftPlanMany(plan, 2, n,
                                   strides, 1, pipe->ring.stride.grid*pipe->param.grid_size,
                                   strides, 1, pipe->ring.stride.grid*pipe->param.grid_size,
                                   CUFFT_C2C, 1))){
        fprintf(stderr, "Cannot make cuFFT plan for grid of size %zu (%d)\n",
                        pipe->param.grid_size, (int)cufftError);
        return cufftError;
    }
    return CUFFT_SUCCESS;
}

static cudaError_t   fip_image_cuda_free_mem                 (fip_image_cuda_state*     pipe){
    cudaFree    (pipe->ring.vis_bin_gpu);
    cudaFree    (pipe->ring.transform_gpu);
    cudaFree    (pipe->ring.grid_gpu);
    cudaFree    (pipe->ring.image_gpu);

    cudaFree    (pipe->wrkspc.cufft.ptr);
    cudaFree    (pipe->wrkspc.conv_corr_kernel);

    cudaFreeHost(pipe->ring.vis_bin_pinned);
    cudaFreeHost(pipe->ring.transform_pinned);
    cudaFreeHost(pipe->ring.image_pinned);

    return cudaSuccess;
}

static cudaError_t   fip_image_cuda_alloc_mem                (fip_image_cuda_state*     pipe){
    cudaError_t cudaError;

    size_t num_baselines       = pipe->param.num_baselines;
    size_t grid_size           = pipe->param.grid_size;
    size_t image_size          = pipe->param.image_size;

    cudaMallocPitch(&pipe->ring.vis_bin_gpu,
                    &pipe->ring.stride.vis_bin,
                    num_baselines * sizeof(float),
                    pipe->ring.depth.vis_bin * (2+2));
    cudaMallocPitch(&pipe->ring.grid_gpu,
                    &pipe->ring.stride.grid,
                    grid_size     * sizeof(cuComplex),
                    pipe->ring.depth.grid    * grid_size);
    cudaMallocPitch(&pipe->ring.image_gpu,
                    &pipe->ring.stride.image,
                    image_size    * sizeof(float),
                    pipe->ring.depth.image   * image_size);

    pipe->ring.stride.vis_bin        /= sizeof(float);
    pipe->ring.stride.grid           /= sizeof(cuComplex);
    pipe->ring.stride.image          /= sizeof(float);

    /**
     * We do things a bit differently for transform_gpu, given that it is
     * a fairly small, 3x3 matrix. We decide on the stride first (for
     * efficiency, round this up to the next natural power of 2 (16), and
     * allocate the requisite multiple of that memory using cudaMalloc().
     */

    pipe->ring.stride.transform_gpu = 16;
    cudaMalloc     (&pipe->ring.transform_gpu,
                     pipe->ring.depth.transform_gpu  *
                     pipe->ring.stride.transform_gpu * sizeof(float));

    cudaMalloc     (&pipe->wrkspc.cufft.ptr,            pipe->wrkspc.cufft.sz);
    cudaMalloc     (&pipe->wrkspc.conv_corr_kernel,     (image_size/2+1)                                   * sizeof(float));

    cudaMallocHost (&pipe->ring.vis_bin_pinned,         pipe->ring.depth.vis_bin * num_baselines  *  (2+2) * sizeof(float));
    cudaMallocHost (&pipe->ring.transform_pinned,       pipe->ring.depth.vis_bin *         3  *          3 * sizeof(float));
    cudaMallocHost (&pipe->ring.image_pinned,           pipe->ring.depth.result  * image_size * image_size * sizeof(float));

    if((cudaError = cudaGetLastError())){
        fprintf(stderr, "ERROR! Failed to allocate memmory.\n"
                        "CUDA error code: %d; string: %s;\n",
                        (int)cudaError,
                        cudaGetErrorString(cudaError));
        fip_image_cuda_free_mem(pipe);
    }

    return cudaError;
}

static float*        fip_image_cuda_calc_ring_vis_pinned      (fip_image_cuda_state*     pipe, size_t i){
    i %= pipe->ring.depth.vis_bin;
    return (float*)pipe->ring.vis_bin_pinned +
                   pipe->param.num_baselines * (2+2) * i;
}

static cufftComplex* fip_image_cuda_calc_ring_vis_gpu         (fip_image_cuda_state*     pipe, size_t i){
    i %= pipe->ring.depth.vis_bin;
    return (cufftComplex*)((float*)pipe->ring.vis_bin_gpu    +
                                   pipe->ring.stride.vis_bin * (i*(2+2) + 0));
}

static float*        fip_image_cuda_calc_ring_coords_pinned   (fip_image_cuda_state*     pipe, size_t i){
    return (float*)fip_image_cuda_calc_ring_vis_pinned(pipe, i) + pipe->param.num_baselines*2;
}

static float*        fip_image_cuda_calc_ring_coords_gpu      (fip_image_cuda_state*     pipe, size_t i){
    return (float*)fip_image_cuda_calc_ring_vis_gpu(pipe, i) + pipe->ring.stride.vis_bin*2;
}

static float       (*fip_image_cuda_calc_ring_transform_pinned(fip_image_cuda_state*     pipe, size_t i))[3]{
    i %= pipe->ring.depth.vis_bin;
    return (float(*)[3])((float*)pipe->ring.transform_pinned + 3*3*i);
}

static float       (*fip_image_cuda_calc_ring_transform_gpu   (fip_image_cuda_state*     pipe, size_t i))[3]{
    i %= pipe->ring.depth.transform_gpu;
    return (float(*)[3])((float*)pipe->ring.transform_gpu +
                                 pipe->ring.stride.transform_gpu * i);
}

static const float (*fip_image_cuda_calc_ring_transform_gpu_c (fip_image_cuda_state*     pipe, size_t i))[3]{
    return (const float(*)[3])fip_image_cuda_calc_ring_transform_gpu(pipe, i);
}

static cufftComplex* fip_image_cuda_calc_ring_grid_gpu        (fip_image_cuda_state*     pipe, size_t i){
    i %= pipe->ring.depth.grid;
    return (cufftComplex*)pipe->ring.grid_gpu    +
                          pipe->param.grid_size  *
                          pipe->ring.stride.grid * i;
}

static float*        fip_image_cuda_calc_ring_image_gpu       (fip_image_cuda_state*     pipe, size_t i){
    i %= pipe->ring.depth.image;
    return (float*)pipe->ring.image_gpu    +
                   pipe->param.image_size  *
                   pipe->ring.stride.image * i;
}

static float*        fip_image_cuda_calc_ring_image_pinned    (fip_image_cuda_state*     pipe, size_t i){
    i %= pipe->ring.depth.result;
    return (float*)pipe->ring.image_pinned +
                   pipe->param.image_size  *
                   pipe->param.image_size  * i;
}


typedef struct{
    fip_image_cuda_state*    pipe;
    void*                    userdata0;
    void*                    userdata1;
    fip_image_cuda_input_cb  input_cb;
    fip_image_cuda_output_cb output_cb;
} fip_image_cuda_callback_state;

static void          fip_image_cuda_stage_data_read           (void* const p){
    fip_image_cuda_callback_state* state = (fip_image_cuda_callback_state*)p;
    fip_image_cuda_state*          pipe  = state->pipe;

    state->input_cb (state->userdata0,
                     state->userdata1,
                     fip_image_cuda_calc_ring_vis_pinned      (pipe, 0),
                     fip_image_cuda_calc_ring_coords_pinned   (pipe, 0),
                     fip_image_cuda_calc_ring_transform_pinned(pipe, 0),
                     pipe->param.num_baselines);
}

static void          fip_image_cuda_stage_data_write          (void* const p){
    fip_image_cuda_callback_state* state = (fip_image_cuda_callback_state*)p;
    fip_image_cuda_state*          pipe  = state->pipe;

    state->output_cb(state->userdata0,
                     state->userdata1,
                     fip_image_cuda_calc_ring_image_pinned    (pipe, 0),
                     pipe->param.image_size);
}

int                  fip_image_cuda                          (fip_image_cuda_state*    pipe,
                                                              fip_image_cuda_input_cb  callback_input,
                                                              fip_image_cuda_output_cb callback_output,
                                                              void*                    userdata0,
                                                              void*                    userdata1){
    const float      conv_corr_norm_factor = 2.4937047051153827;
    const float      inv_num_baselines     = 1.0f/pipe->param.num_baselines;

    cufftHandle      cufft_plan;

    size_t           i = 0;

    fip_image_cuda_callback_state pipe_state = {
        pipe,
        userdata0,
        userdata1,
        callback_input,
        callback_output,
    };


    /**
     * Select device and query its properties.
     * Plan memory allocations, but do not carry them out yet.
     * Plan CUDA kernel launch parameters.
     */

    if(fip_image_cuda_select_device(pipe))
        return -1;
    if(fip_image_cuda_plan_mem(pipe))
        return -1;
    if(fip_image_cuda_plan_launch(pipe))
        return -1;


    /**
     * Ring Buffer and Miscellaneous memory allocations and initializations.
     */

    if(fip_image_cuda_alloc_mem(pipe))
        return -1;


    /**
     * cuFFT Plan creation
     */

    if(fip_image_cuda_plan_fft(pipe, &cufft_plan))
        return -1;


    /**
     * Main Loop
     *
     * Begin by calculating the coefficients of a convolution kernel that are static
     * for the entire duration of the loop.
     */

    fip_cuda_kernel_convkernel  (pipe->launch.Bk,
                                 pipe->launch.Tk, 0,
                                 cudaStreamDefault,
                                 pipe->wrkspc.conv_corr_kernel,
                                 pipe->param.image_size,
                                 pipe->param.grid_size,
                                 conv_corr_norm_factor);


    /* data_read */
    fip_image_cuda_stage_data_read(&pipe_state);


    /* copy_gpu */
    cudaMemcpyAsync         (fip_image_cuda_calc_ring_transform_gpu   (pipe, i),
                             fip_image_cuda_calc_ring_transform_pinned(pipe, i),
                             3            *            3 * sizeof(float),
                             cudaMemcpyHostToDevice,
                             cudaStreamDefault);
    cudaMemcpyAsync         (fip_image_cuda_calc_ring_vis_gpu         (pipe, i),
                             fip_image_cuda_calc_ring_vis_pinned      (pipe, i),
                             pipe->param.num_baselines   * sizeof(cufftComplex),
                             cudaMemcpyHostToDevice,
                             cudaStreamDefault);
    cudaMemcpyAsync         (fip_image_cuda_calc_ring_coords_gpu      (pipe, i),
                             fip_image_cuda_calc_ring_coords_pinned   (pipe, i),
                             pipe->param.num_baselines * 2 * sizeof(float),
                             cudaMemcpyHostToDevice,
                             cudaStreamDefault);


    /* gridding */
    cudaMemsetAsync         (fip_image_cuda_calc_ring_grid_gpu        (pipe, i), 0,
                             pipe->ring.stride.grid *
                             pipe->param.grid_size  * sizeof(cufftComplex),
                             cudaStreamDefault);
    fip_cuda_kernel_gridding(pipe->launch.Bg,
                             pipe->launch.Tg, 0,
                             cudaStreamDefault,
                             fip_image_cuda_calc_ring_grid_gpu        (pipe, i),
                             fip_image_cuda_calc_ring_vis_gpu         (pipe, i), // Vis_real, Vis_imag
                             fip_image_cuda_calc_ring_coords_gpu      (pipe, i), // Bin
                             fip_image_cuda_calc_ring_transform_gpu_c (pipe, i), // V
                             pipe->ring.stride.grid,
                             pipe->param.grid_size,
                             pipe->param.num_baselines,
                             pipe->param.cell_size * pipe->param.grid_size);


    /* fft */
    cufftExecC2C            (cufft_plan,
                             fip_image_cuda_calc_ring_grid_gpu        (pipe, i),
                             fip_image_cuda_calc_ring_grid_gpu        (pipe, i),
                             CUFFT_INVERSE);


    /* interpolation */
    cudaMemset              (fip_image_cuda_calc_ring_image_gpu       (pipe, i), 0,
                             pipe->ring.stride.image *
                             pipe->param.image_size  * sizeof(float));
    fip_cuda_kernel_interp  (pipe->launch.Bs,
                             pipe->launch.Ts, 0,
                             cudaStreamDefault,
                             fip_image_cuda_calc_ring_image_gpu       (pipe, i),
                             fip_image_cuda_calc_ring_grid_gpu        (pipe, i),
                             fip_image_cuda_calc_ring_transform_gpu_c (pipe, i),
                             pipe->ring.stride.image,
                             pipe->param.image_size,
                             pipe->ring.stride.grid,
                             pipe->param.grid_size,
                             pipe->param.cell_size,
                             pipe->wrkspc.conv_corr_kernel,
                             conv_corr_norm_factor,
                             inv_num_baselines);


    /* copy_cpu */
    cudaMemcpy2D            (fip_image_cuda_calc_ring_image_pinned   (pipe, i),
                             pipe->param.image_size   * sizeof(float),
                             fip_image_cuda_calc_ring_image_gpu       (pipe, i),
                             pipe->ring.stride.image  * sizeof(float),
                             pipe->param.image_size   * sizeof(float),
                             pipe->param.image_size,
                             cudaMemcpyDeviceToHost);


    /* data_write */
    fip_image_cuda_stage_data_write(&pipe_state);

    cufftDestroy(cufft_plan);

    fip_image_cuda_free_mem      (pipe);

    return 0;
}
