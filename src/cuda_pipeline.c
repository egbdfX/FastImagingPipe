/* Includes */
#include <stdio.h>
#include <stdarg.h>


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
#include <npp.h>


/**
 * cuFFT apparently only introduced the CUFFT_PLAN_NULL initialized in
 * CUDA 13. Define our own copy in case we are building with CUDA <13.
 */

#ifndef CUFFT_PLAN_NULL
#define CUFFT_PLAN_NULL -1
#endif


#include "fip/cuda_kernels.h"
#include "fip/cuda_pipeline.h"
#include "fip/matrix_utils.h"


/* Defines */

/**
 * cudaEventRecordWithFlags() was only introduced in CUDA 11.2+.
 * Silently fall back to cudaEventRecord() in its absence.
 * Also silence the "unused" warning about flags in that case.
 */

#if CUDART_VERSION < 11020
#define cudaEventRecordWithFlags(event, stream, flags)  \
        ((void)(flags), cudaEventRecord((event), (stream)))
#endif



/* Enums */
enum fip_pipe_cuda_ring{
    RING_VIS_PIN,
    RING_VIS_GPU,
    RING_XFORM_GPU,
    RING_GRID_GPU,
    RING_IMAGE_GPU,
    RING_RESULT_GPU,
    RING_RESULT_PIN,
};
typedef enum fip_pipe_cuda_ring fip_pipe_cuda_ring;

enum fip_pipe_cuda_event{
    /* Pre-loop Events */
    PIPE_START           = -2,
    LOOP_START,

    /* Loop Events */
    ITER_START           =  0,  /* Loop iteration (i) start */

    ITER_DATA_READ_PREP  = ITER_START,
                                /* Preparing to read data into pinned input buffer */
    ITER_DATA_READ_READY,       /* Ready     to read data into pinned input buffer */
    ITER_DATA_READ_DONE,        /* Data     has been read into pinned input buffer */

    ITER_COPY_GPU_PREP   = ITER_DATA_READ_DONE,
                                /* Preparing to copy data to GPU */
    ITER_COPY_GPU_READY,        /* Ready     to copy data to GPU */
    ITER_COPY_GPU_DONE,         /* Data   has been copied to GPU */

    ITER_GRIDDING_PREP   = ITER_COPY_GPU_DONE,
                                /* Preparing to grid data */
    ITER_GRIDDING_READY,        /* Ready     to grid data */
    ITER_GRIDDING_DONE,         /* Gridding      complete */

    ITER_FFT_PREP        = ITER_GRIDDING_DONE,
                                /* Preparing to FFT data */
    ITER_FFT_READY,             /* Ready     to FFT data */
    ITER_FFT_DONE,              /* FFT          complete */

    ITER_INTERP_PREP     = ITER_FFT_DONE,
                                /* Preparing to interpolate image */
    ITER_INTERP_READY,          /* Ready     to interpolate image */
    ITER_INTERP_DONE,           /* Interpolation         complete */

    ITER_TLISI_PREP      = ITER_INTERP_DONE,
                                /* Preparing to execute tLISI */
    ITER_TLISI_READY,           /* Ready     to execute tLISI */
    ITER_TLISI_DONE,            /* tLISI             executed */

    ITER_COPY_CPU_PREP   = ITER_TLISI_DONE,
                                /* Preparing to copy data from GPU to pinned output buffer */
    ITER_COPY_CPU_READY,        /* Ready     to copy data from GPU to pinned output buffer */
    ITER_COPY_CPU_DONE,         /* Data   has been copied from GPU to pinned output buffer */

    ITER_DATA_WRITE_PREP = ITER_COPY_CPU_DONE,
                                /* Preparing  to write out data from pinned output buffer */
    ITER_DATA_WRITE_READY,      /* Ready      to write out data from pinned output buffer */
    ITER_DATA_WRITE_DONE,       /* Data    has been written out from pinned output buffer */

    ITER_END,                   /* Loop iteration (i) end.
                                   Not identical to ITER_DATA_WRITE for first 2 iterations. */
    ITER_NUM_EVENTS,            /* Number of loop events being recorded. */

    /* Special events */
    PIPE_1STOUT,                /* First output from pipe (end of third iteration) */

    /* Post-loop Events */
    LOOP_END,
    PIPE_END,
};
typedef enum fip_pipe_cuda_event fip_pipe_cuda_event;



/* Structure Definitions */
struct fip_pipe_cuda_state{
    /**
     * Basic Parameters
     */

    struct{
        int    verbose;
        int    single_image_mode;
        int    num_dimensions;
        int    num_baselines;
        size_t image_size;
        float  cell_size;
        size_t grid_size;
        size_t unit_size;
        size_t unit_num;
        int    max_chebyshev_moments;
        int    min_chebyshev_moments;
        float  target_error;
        float  target_alpha;
        int    is_signed;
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
     * CUDA Stream Management
     */

    struct{
        cudaStream_t data_read;
        cudaStream_t copy_gpu;
        cudaStream_t gridding;
        cudaStream_t fft;
        cudaStream_t interpolation;
        cudaStream_t tlisi;
        cudaStream_t copy_cpu;
        cudaStream_t data_write;
    } stream;


    /**
     * CUDA Event  Management
     */

    struct{
        cudaEvent_t  pipestart;
        cudaEvent_t  fftplan;
        cudaEvent_t  malloc;
        cudaEvent_t  coeffsready;
        cudaEvent_t  loopstart;
        cudaEvent_t  iter[1500][ITER_NUM_EVENTS];
        cudaEvent_t  loopend;
        cudaEvent_t  pipeend;
        cudaEvent_t  pipe1stout;
        struct{
            cudaEvent_t* vis_pinned;
            cudaEvent_t* vis_gpu;
            cudaEvent_t* transform_gpu;
            cudaEvent_t* grid_gpu;
            cudaEvent_t* image_gpu;
            cudaEvent_t* result_gpu;
            cudaEvent_t* result_pinned;
        } ring;
    } events;


    /**
     * CUDA Kernel Launch Configurations
     *
     * There are at least four typical launch configurations:
     *
     *   NAME            #THRD  #BLOCK                             SHMEM
     *   "s" (Square):   32x32, ~image_size/32 x ~image_size/32
     *   "k" (Convolve): 1024,  ~(image_size/2+1)/1024
     *   "g" (Gridding): 1024,  ~num_baselines/1024
     *   "t" (TLISI):    1024,   unit_num*unit_num                 3*1024 floats
     */

    struct{
        dim3   Ts, Bs;
        dim3   Tk, Bk;
        dim3   Tg, Bg;
        dim3   Tt, Bt;
        size_t St;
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
     *   # max_gpu
     *       - Shape (depth=4)
     *       - Depth: >= 4.
     *         - Identical to image_gpu's.
     *       - Dtype:    float
     *       - Stride:   1
     *       - Location: GPU memory.
     *       - Content:
     *         - One single-precision float. The maximum floating-point value of
     *           the corresponding image in the image_gpu ring buffer.
     *       - Must be kept in 1-to-1 correspondence with image_gpu.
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
            size_t  vis_bin;       // % 2
            size_t  transform_gpu; // % 8
            size_t  grid;          // % 2 or 3
            size_t  image;         // % >= 4
            size_t  result;        // % 2
        } depth, stride;

        void*       vis_bin_pinned;
        void*       vis_bin_gpu;
        void*       transform_pinned;
        void*       transform_gpu;
        void*       grid_gpu;
        void*       image_gpu;
        void*       max_gpu;
        void*       result_gpu;
        void*       result_pinned;
    } ring;

    struct{
        struct{
            void*            ptr;
            size_t           sz;
            cufftHandle      plan;
        } cufft;

        struct{
            void*            ptr;
            size_t           sz;
            NppStreamContext ctx;
            NppiSize         image_size;
        } npp;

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

static size_t        ceiling_divide(size_t a, size_t b){
    size_t q =  a/b;
    return q + (a > q*b);
}

/**
 * @brief Round Up.
 *
 * Round X to the next multiple of A.
 *
 * @param [in]  X  Value.
 * @param [in]  A  Alignment. If 0, assume alignment of 1 byte (none).
 * @return X, rounded up to next multiple of A.
 */

static size_t        round_up(size_t x, size_t a){
    a = a<1 ? 1 : a;
    return ceiling_divide(x, a) * a;
}

/**
 * @brief Clamp floating-point value to range [lo, hi] inclusive.
 *
 * @param [in] lo  Minimum value
 * @param [in] hi  Maximum value
 * @param [in] x   Value to be clamped, if necessary
 * @return         Clamped value.
 */

static double        fclamp (double lo, double hi, double x){
    return fmax (lo, fmin (hi, x));
}
static float         fclampf(float  lo, float  hi, float  x){
    return fmaxf(lo, fminf(hi, x));
}

/**
 * @brief Efficiently compute maximum value of |t3| in closed form.
 *
 * MATHEMATICAL SETTING
 *
 * We have an orthonormal matrix V and a vector t. We seek the maximum possible
 * absolute value of t's third element, subject to the constraints that the
 * norms of vx3 and t+vx3 are both unity:
 *
 *     (t1+v13)^2 + (t2+v23)^2 + (t3+v33)^2 = 1
 *        (v13)^2 +    (v23)^2 +    (v33)^2 = 1   (from orthonormality of V)
 *
 *
 * MATHEMATICAL DERIVATIONS
 *
 * From these equations, solving for t3, we have:
 *
 *     t3  = sgn(v33) * sqrt(1 - (t1+v13)^2 - (t2+v23)^2) - v33
 *
 * Some manipulations allow us to discover that
 *
 *    |t3| = | sqrt(1 -    (v13)^2 -    (v23)^2) -
 *             sqrt(1 - (t1+v13)^2 - (t2+v23)^2) |
 *         = | sqrt(1 -    (v13)^2 -    (v23)^2) -
 *             sqrt(1 - t1^2 - 2*t1*v13 - v13^2 - t2^2 - 2*t2*v23 - v23^2) |
 *
 * Since the quantity under the radical must be non-negative and the
 * square root is monotonic increasing, |t3| must be maximized when the
 * difference of the quantities under the radicals are maximized, in one or the
 * other direction.
 *
 * Striking out the common terms under the radicals, name their difference Q:
 *
 *      Q  = t1^2 + t2^2 + 2*t1*v13 + 2*t2*v23
 *         = t.t + 2t.v           , t = [t1  t2]
 *                                  v = [v13 v23]
 *
 *      Q <= 1 - v13^2 - v23^2 = v33^2
 *
 * of which we seek the extremas. From the Cauchy-Schwartz inequality, we know
 * that this quantity is optimized when t and v are linearly dependent, i.e.:
 *
 *      t = lambda*v
 *
 * with a choice of lambda maximizing or minimizing Q under the constraint that
 * Q must be less than v33^2. The maximum of |t3| will be found at one of these
 * extremas. However, elementwise clamping of the elements of vector t to stay
 * within bounds may rotate the vector t and cause the equation to no longer be
 * satisfied. This is not a problem, however, as Q is component-wise separable:
 *
 *      Q  = t.t + 2t.v
 *         = t1^2 + 2*t1*v13   (x-contribution)
 *          +t2^2 + 2*t2*v23   (y-contribution)
 *
 * Thus, the components can be separately optimized.
 *
 *
 * OPTIMIZING Q
 *
 *   MAXIMIZING Q (Q+)
 *
 *   To maximize Q, evaluate it at the corners of the image, maximally far
 *   from the origin. Because Q = t.t + 2t.v is separable in x and y coordinates,
 *   the contributions of both components can be maximized separately and combined.
 *   Two possible cases are then possible:
 *
 *     - The maximal corner results in Q+ <= v33^2. In that case we are done.
 *     - The maximal corner results in Q+ >  v33^2. In that case, there exists
 *       a location between the origin and that corner which is on the boundary
 *       and attains the maximum Q+ = v33^2.
 *
 *   MINIMIZING Q (Q-)
 *
 *   To minimize Q, evaluate it at the minimizer of Q, t = [-v13, -v23], provided
 *   it is within range. Again, because Q = t.t + 2t.v is separable in x and y
 *   coordinates, it can be minimized in both coordinates separately, and the
 *   coordinates can be clamped into range separately.
 *
 *
 * COMPUTING |t3| FROM Q
 *
 * |t3| can then be retrieved from Q and |v33| with
 *
 *      |t3| = | |v33| - |sqrt(|v33|^2 - Q)| |
 *
 * For clarity, substituting h = |v33|, we obtain
 *
 *      |t3| = |  h    -  sqrt(  h*h   - Q)  |
 *
 * This is an expression extremely prone to numerical cancellation, but it can
 * be stabilized with
 *
 *           = | (h - sqrt(h*h-Q)) * (h + sqrt(h*h-Q)) / (h + sqrt(h*h-Q)) |
 *           = | (h^2 + h*sqrt(h*h-Q) - h*sqrt(h*h-Q) - sqrt(h*h-Q)^2) / (h + sqrt(h*h-Q)) |
 *           = | (h^2 - (h*h-Q)) / (h + sqrt(h*h-Q)) |
 *           = | q / (h + sqrt(h*h-Q)) |
 *
 *
 * COMPUTING MAXIMAL |t3| FROM Q+ AND Q-
 *
 * Using the above formula, evaluate |t3| at both Q+ and Q-.
 * Return the larger of these two estimates.
 *
 *
 * @param [in]  V           The 3x3 transform matrix.
 * @param [in]  tmin        The minimal t coordinate.
 *                          Likely to be      - 0.5 * cell_size *  image_size.
 * @param [in]  tmax        The maximal t coordinate.
 *                          Likely to be tmin + 1.0 * cell_size * (image_size-1).
 */

static double calc_max_abs_t3(const double V[3][3], const double tmin, const double tmax){
    const double V02 = V[0][2];
    const double V12 = V[1][2];
    const double V22 = V[2][2];
    const double h   = fabs(V22);

    /* Clamp minimizer t=[-v13, -v23] within these bounds. */
    const double t0m = fclamp(tmin, tmax, -V02);
    const double t1m = fclamp(tmin, tmax, -V12);

    /* Separable contributions to Q = t.t + t.v at corner maximizers and at clamped minimizer. */
    const double qxm = tmin * (tmin + 2*V02); /* Q+ contribution from Q-maximizing minimal x */
    const double qxM = tmax * (tmax + 2*V02); /* Q+ contribution from Q-maximizing maximal x */
    const double qym = tmin * (tmin + 2*V12); /* Q+ contribution from Q-maximizing minimal y */
    const double qyM = tmax * (tmax + 2*V12); /* Q+ contribution from Q-maximizing maximal y */
    const double qxo = t0m  * (t0m  + 2*V02); /* Q- contribution from Q-minimizing clamped-into-range x */
    const double qyo = t1m  * (t1m  + 2*V12); /* Q- contribution from Q-minimizing clamped-into-range y */

    /* Combine separable contributions into Q+ and Q-. Clamp Q+ at its maximum, h^2. */
    const double qM  = fmin(h*h, fmax(qxm, qxM) + fmax(qym, qyM));
    const double qm  =                      qxo + qyo;

    /* Evaluate |t3| at Q+ and Q- and select the greater of the two as the maximizer. */
    const double dM  = h + sqrt(h*h - qM), t3M = dM>0 ? fabs(qM)/dM : 0;
    const double dm  = h + sqrt(h*h - qm), t3m = dm>0 ? fabs(qm)/dm : 0;
    return fmax(t3M, t3m);
}

/**
 * @brief Select number of Chebyshev terms.
 *
 * @param [in] alpha_max  Maximum "alpha" quantity expected to be encountered
 *                        by the GPU kernels. At larger alpha, the expansions
 *                        become less accurate and begin exceeding error targets.
 * @return Recommended number of Chebyshev terms.
 *
 * @note This was generated for a hard-coded error target. In the future, it
 *       should be retired and replaced with a dynamic computation elsewhere.
 */

static int select_cheb_terms(float alpha_max){
    if     (alpha_max <=  1.3f) return  8;
    else if(alpha_max <=  5.8f) return 16;
    else if(alpha_max <= 11.2f) return 24;
    else                        return 32;
}



/* FIP CUDA pipeline functions */

int                  fip_pipe_cuda_alloc                     (fip_pipe_cuda_state**    pipe_ptr){
    fip_pipe_cuda_state* pipe;

    if(!pipe_ptr || !(pipe = calloc(1, sizeof(*pipe))))
        return -1;

    /* Set non-zero defaults */
    pipe->param.num_dimensions        = 2;
    pipe->param.image_size            = 1024;
    pipe->param.grid_size             = 1536;
    pipe->param.cell_size             = 0.000020595;
    pipe->param.unit_size             = 32;
    pipe->param.unit_num              = 32;
    pipe->param.min_chebyshev_moments =  8;
    pipe->param.max_chebyshev_moments = 32;
    pipe->param.target_error          = 1e-2;
    pipe->param.target_alpha          = 10.0f;

    /* Initialize non-zero resources */
    pipe->wrkspc.cufft.plan           = CUFFT_PLAN_NULL;

    /* Publish pointer. */
    *pipe_ptr = pipe;
    return 0;
}

int                  fip_pipe_cuda_set_opt                   (fip_pipe_cuda_state*     pipe,
                                                              fip_pipe_option          opt,
                                                              void*                    val){
    char* end = NULL;
    int   ord = 0;
    switch(opt){
        case FIP_PIPE_OPT_VERBOSITY_LEVEL:
        case FIP_PIPE_OPT_SINGLE_IMAGE_MODE:
        case FIP_PIPE_OPT_NUM_DIMENSIONS:
        case FIP_PIPE_OPT_MIN_CHEBYSHEV_MOMENTS:
        case FIP_PIPE_OPT_MAX_CHEBYSHEV_MOMENTS:
        case FIP_PIPE_OPT_BIG_ENDIAN:
        case FIP_PIPE_OPT_SIGNED:
            return fip_pipe_cuda_set_opt_int (pipe, opt, *(int*)val);
        case FIP_PIPE_OPT_NUM_BASELINES:
        case FIP_PIPE_OPT_IMAGE_SIZE:
        case FIP_PIPE_OPT_UNIT_SIZE:
        case FIP_PIPE_OPT_UNIT_NUM:
            return fip_pipe_cuda_set_opt_uint(pipe, opt, *(size_t*)val);
        case FIP_PIPE_OPT_CELL_SIZE:
        case FIP_PIPE_OPT_TARGET_ERROR:
        case FIP_PIPE_OPT_TARGET_ALPHA:
            return fip_pipe_cuda_set_opt_flt (pipe, opt, *(float*)val);
        case FIP_PIPE_OPT_GPU_ORDINAL:
            ord = strtoll((const char*)val, &end, 10);
            if(end == (char*)val || *end)
                return -1;
            return fip_pipe_cuda_set_opt_int (pipe, opt, ord);
        default:
            return -1;
    }
    return 0;
}
int                  fip_pipe_cuda_set_opt_int               (fip_pipe_cuda_state*     pipe,
                                                              fip_pipe_option          opt,
                                                              intmax_t                 val){
    switch(opt){
        case FIP_PIPE_OPT_VERBOSITY_LEVEL:        pipe->param.verbose               = val; break;
        case FIP_PIPE_OPT_SINGLE_IMAGE_MODE:      pipe->param.single_image_mode     = val; break;
        case FIP_PIPE_OPT_NUM_DIMENSIONS:         pipe->param.num_dimensions        = val; break;
        case FIP_PIPE_OPT_MIN_CHEBYSHEV_MOMENTS:  pipe->param.min_chebyshev_moments = val; break;
        case FIP_PIPE_OPT_MAX_CHEBYSHEV_MOMENTS:  pipe->param.max_chebyshev_moments = val; break;
        case FIP_PIPE_OPT_BIG_ENDIAN:             pipe->param.big_endian            = val; break;
        case FIP_PIPE_OPT_SIGNED:                 pipe->param.is_signed             = val; break;
        case FIP_PIPE_OPT_GPU_ORDINAL:            pipe->device.ordinal              = val; break;
        default:
            return -1;
    }
    return 0;
}
int                  fip_pipe_cuda_set_opt_uint              (fip_pipe_cuda_state*     pipe,
                                                              fip_pipe_option          opt,
                                                              uintmax_t                val){
    switch(opt){
        case FIP_PIPE_OPT_NUM_BASELINES: pipe->param.num_baselines = val; break;
        case FIP_PIPE_OPT_UNIT_SIZE:     pipe->param.unit_size     = val; break;
        case FIP_PIPE_OPT_UNIT_NUM:      pipe->param.unit_num      = val; break;
        case FIP_PIPE_OPT_IMAGE_SIZE:
            pipe->param.image_size    = val;
            pipe->param.grid_size     = (pipe->param.image_size*3+1)/2; /* x1.5, rounding up; */
        break;
        default:
            return -1;
    }
    return 0;
}
int                  fip_pipe_cuda_set_opt_flt               (fip_pipe_cuda_state*     pipe,
                                                              fip_pipe_option          opt,
                                                              float                    val){
    switch(opt){
        case FIP_PIPE_OPT_CELL_SIZE:     pipe->param.cell_size     = val; break;
        case FIP_PIPE_OPT_TARGET_ERROR:  pipe->param.target_error  = val; break;
        case FIP_PIPE_OPT_TARGET_ALPHA:  pipe->param.target_alpha  = val; break;
        default:
            return -1;
    }
    return 0;
}
int                  fip_pipe_cuda_set_opt_dbl               (fip_pipe_cuda_state*     pipe,
                                                              fip_pipe_option          opt,
                                                              double                   val){
    (void)pipe;
    (void)opt;
    (void)val;
    switch(opt){
        default:
            return -1;
    }
    return 0;
}
int                  fip_pipe_cuda_get_opt                   (fip_pipe_cuda_state*     pipe,
                                                              fip_pipe_option          opt,
                                                              void*                    val){
    switch(opt){
        #define SIMPLE_CASE(e, src) \
            case e: memcpy(val, &src, sizeof(src)); break;
        SIMPLE_CASE(FIP_PIPE_OPT_VERBOSITY_LEVEL,       pipe->param.verbose)
        SIMPLE_CASE(FIP_PIPE_OPT_SINGLE_IMAGE_MODE,     pipe->param.single_image_mode)
        SIMPLE_CASE(FIP_PIPE_OPT_NUM_BASELINES,         pipe->param.num_baselines)
        SIMPLE_CASE(FIP_PIPE_OPT_IMAGE_SIZE,            pipe->param.image_size)
        SIMPLE_CASE(FIP_PIPE_OPT_CELL_SIZE,             pipe->param.cell_size)
        SIMPLE_CASE(FIP_PIPE_OPT_UNIT_SIZE,             pipe->param.unit_size)
        SIMPLE_CASE(FIP_PIPE_OPT_UNIT_NUM,              pipe->param.unit_num)
        SIMPLE_CASE(FIP_PIPE_OPT_NUM_DIMENSIONS,        pipe->param.num_dimensions)
        SIMPLE_CASE(FIP_PIPE_OPT_MIN_CHEBYSHEV_MOMENTS, pipe->param.min_chebyshev_moments)
        SIMPLE_CASE(FIP_PIPE_OPT_MAX_CHEBYSHEV_MOMENTS, pipe->param.max_chebyshev_moments)
        SIMPLE_CASE(FIP_PIPE_OPT_TARGET_ERROR,          pipe->param.target_error)
        SIMPLE_CASE(FIP_PIPE_OPT_TARGET_ALPHA,          pipe->param.target_alpha)
        SIMPLE_CASE(FIP_PIPE_OPT_SIGNED,                pipe->param.is_signed)
        SIMPLE_CASE(FIP_PIPE_OPT_BIG_ENDIAN,            pipe->param.big_endian)
        #undef  SIMPLE_CASE
        case FIP_PIPE_OPT_GPU_ORDINAL:
        default:
            return -1;
    }
    return 0;
}

void                 fip_pipe_cuda_free                      (fip_pipe_cuda_state*     pipe){
    free(pipe);
}

void                 fip_pipe_cuda_clear                     (fip_pipe_cuda_state**    pipe_ptr){
    if(pipe_ptr){
        fip_pipe_cuda_free(*pipe_ptr);
        *pipe_ptr = NULL;
    }
}

static int           fip_pipe_cuda_logv                      (fip_pipe_cuda_state*     pipe,
                                                              int                      level,
                                                              const char*              fmt,
                                                              va_list                  ap){
    if(pipe->param.verbose < level)
        return 0;

    return vfprintf(stdout, fmt, ap);
}

#if __GNUC__ >= 4
__attribute__((format(printf, 3, 4)))
#endif
static int           fip_pipe_cuda_log                       (fip_pipe_cuda_state*     pipe,
                                                              int                      level,
                                                              const char*              fmt,
                                                              ...){
    va_list ap;
    int     ret;

    if(pipe->param.verbose < level)
        return 0;

    va_start(ap, fmt);
    ret = fip_pipe_cuda_logv(pipe, level, fmt, ap);
    va_end(ap);
    return ret;
}

static cudaError_t   fip_pipe_cuda_device_select             (fip_pipe_cuda_state*     pipe){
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

    fip_pipe_cuda_log(pipe, 10, "[Device] GPU %d: %s (UUID: %s, PCIe %s)\n",
                      pipe->device.ordinal,
                      pipe->device.name,
                      pipe->device.uuid,
                      pipe->device.pci);

    return cudaSuccess;
}

static size_t        fip_pipe_cuda_mem_plan_vis              (fip_pipe_cuda_state*     pipe){
    return pipe->ring.depth.vis_bin       * pipe->param.num_baselines     * sizeof(cuComplex);
}

static size_t        fip_pipe_cuda_mem_plan_coord            (fip_pipe_cuda_state*     pipe){
    return pipe->ring.depth.vis_bin       * pipe->param.num_baselines * 2 * sizeof(float);
}

static size_t        fip_pipe_cuda_mem_plan_transform        (fip_pipe_cuda_state*     pipe){
    /* Deliberately strided 16 floats in memory to align on 128B and avoid false sharing. */
    return pipe->ring.depth.transform_gpu *                            16 * sizeof(float);
}

static size_t        fip_pipe_cuda_mem_plan_grid             (fip_pipe_cuda_state*     pipe){
    return pipe->ring.depth.grid          * pipe->param.grid_size     *
                                            pipe->param.grid_size     *     sizeof(cuComplex);
}

static size_t        fip_pipe_cuda_mem_plan_image            (fip_pipe_cuda_state*     pipe){
    return pipe->ring.depth.image         * pipe->param.image_size    *
                                            pipe->param.image_size    *     sizeof(float);
}

static size_t        fip_pipe_cuda_mem_plan_result           (fip_pipe_cuda_state*     pipe){
    return pipe->ring.depth.result        * pipe->param.unit_num      *
                                            pipe->param.unit_num      *     sizeof(float);
}

static size_t        fip_pipe_cuda_mem_plan_max              (fip_pipe_cuda_state*     pipe){
    return pipe->ring.depth.image                                     *     sizeof(float);
}

static cudaError_t   fip_pipe_cuda_mem_plan                  (fip_pipe_cuda_state*     pipe){
    cudaError_t cudaError;
    size_t      memfree=0, memtotal=0, memest=0;
    size_t      memvis, memcoord, memtrans, memgrid, memimage, memres, memmax;

    if((cudaError = cudaMemGetInfo(&memfree, &memtotal))){
        fprintf(stderr, "Cannot query free memory on selected device! %s (%d)\n",
                        cudaGetErrorString(cudaError), (int)cudaError);
        fflush (stderr);
        return cudaError;
    }

    if(pipe->param.single_image_mode){
        pipe->ring.depth.vis_bin       = 1;
        pipe->ring.depth.transform_gpu = 1;
        pipe->ring.depth.grid          = 1;
        pipe->ring.depth.image         = pipe->param.num_dimensions == 2 ? 1 : 2;
        pipe->ring.depth.result        = 1;
    }else{
        pipe->ring.depth.vis_bin       = 2;
        pipe->ring.depth.transform_gpu = 8;
        pipe->ring.depth.grid          = 3;
        pipe->ring.depth.image         = 5;
        pipe->ring.depth.result        = 2;
    }

    memvis   = fip_pipe_cuda_mem_plan_vis      (pipe);
    memcoord = fip_pipe_cuda_mem_plan_coord    (pipe);
    memtrans = fip_pipe_cuda_mem_plan_transform(pipe);
    memgrid  = fip_pipe_cuda_mem_plan_grid     (pipe);
    memimage = fip_pipe_cuda_mem_plan_image    (pipe);
    memres   = fip_pipe_cuda_mem_plan_result   (pipe);
    memmax   = fip_pipe_cuda_mem_plan_max      (pipe);

    fip_pipe_cuda_log(pipe, 30,
                      "[Plan] Ring Buffer \"vis_bin\"   (depth-%zu): est. %12zu bytes\n"
                      "[Plan] Ring Buffer \"transform\" (depth-%zu): est. %12zu bytes\n"
                      "[Plan] Ring Buffer \"grid\"      (depth-%zu): est. %12zu bytes\n"
                      "[Plan] Ring Buffer \"image\"     (depth-%zu): est. %12zu bytes\n",
                      pipe->ring.depth.vis_bin,
                      memvis + memcoord,
                      pipe->ring.depth.transform_gpu,
                      memtrans,
                      pipe->ring.depth.grid,
                      memgrid,
                      pipe->ring.depth.image,
                      memimage);

    if(pipe->param.single_image_mode){
        memest = memvis   +  /* Visibilities */
                 memcoord +  /* Coordinates */
                 memtrans +  /* Transform */
                 memgrid  +  /* Grid */
                 memimage;   /* Image */
    }else{
        memest = memvis   +  /* Visibilities */
                 memcoord +  /* Coordinates */
                 memtrans +  /* Transform */
                 memgrid  +  /* Grid */
                 memimage +  /* Image */
                 memres   +  /* Result */
                 memmax;     /* Max */

        fip_pipe_cuda_log(pipe, 30,
                          "[Plan] Ring Buffer \"result\"    (depth-%zu): est. %12zu bytes\n"
                          "[Plan] Ring Buffer \"maxall\"    (depth-%zu): est. %12zu bytes\n",
                          pipe->ring.depth.result,
                          memres,
                          pipe->ring.depth.image,
                          memmax);
    }

    fip_pipe_cuda_log(pipe, 30,
                      "[Plan] Estimated [%12zu Needed] %s [%12zu Free]\n"
                      "[Plan] Estimated [%12zu Needed] %s [%12zu Total]\n"
                      "[Plan]            --G--M--K--B             --G--M--K--B\n",
                      memest, memest <= memfree  ? "<=" : "> ", memfree,
                      memest, memest <= memtotal ? "<=" : "> ", memtotal);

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

static cudaError_t   fip_pipe_cuda_launch_plan               (fip_pipe_cuda_state*     pipe){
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

    pipe->launch.Tt.x = 1024;
    pipe->launch.Tt.y = 1;
    pipe->launch.Tt.z = 1;
    pipe->launch.Bt.x = (unsigned)(pipe->param.unit_num * pipe->param.unit_num);
    pipe->launch.Bt.y = 1;
    pipe->launch.Bt.z = 1;
    pipe->launch.St   = 3 * pipe->launch.Tt.x * sizeof(float);

    return cudaSuccess;
}

static cudaError_t   fip_pipe_cuda_stream_clear              (fip_pipe_cuda_state*     pipe){
    pipe->stream.data_read     = NULL;
    pipe->stream.copy_gpu      = NULL;
    pipe->stream.gridding      = NULL;
    pipe->stream.fft           = NULL;
    pipe->stream.interpolation = NULL;
    pipe->stream.tlisi         = NULL;
    pipe->stream.copy_cpu      = NULL;
    pipe->stream.data_write    = NULL;

    return cudaSuccess;
}

static cudaError_t   fip_pipe_cuda_stream_destroy            (fip_pipe_cuda_state*     pipe){
    cudaStreamDestroy(pipe->stream.data_read);
    cudaStreamDestroy(pipe->stream.copy_gpu);
    cudaStreamDestroy(pipe->stream.gridding);
    cudaStreamDestroy(pipe->stream.fft);
    cudaStreamDestroy(pipe->stream.interpolation);
    cudaStreamDestroy(pipe->stream.tlisi);
    cudaStreamDestroy(pipe->stream.copy_cpu);
    cudaStreamDestroy(pipe->stream.data_write);

    fip_pipe_cuda_stream_clear(pipe);

    return cudaSuccess;
}

static cudaError_t   fip_pipe_cuda_stream_create             (fip_pipe_cuda_state*     pipe){
    cudaError_t cudaError = cudaSuccess;

    fip_pipe_cuda_stream_clear(pipe);

    if(cudaStreamCreateWithFlags(&pipe->stream.data_read,     cudaStreamNonBlocking) ||
       cudaStreamCreateWithFlags(&pipe->stream.copy_gpu,      cudaStreamNonBlocking) ||
       cudaStreamCreateWithFlags(&pipe->stream.gridding,      cudaStreamNonBlocking) ||
       cudaStreamCreateWithFlags(&pipe->stream.fft,           cudaStreamDefault)     || /* Internal ND bug? */
       cudaStreamCreateWithFlags(&pipe->stream.interpolation, cudaStreamNonBlocking) ||
       cudaStreamCreateWithFlags(&pipe->stream.tlisi,         cudaStreamNonBlocking) ||
       cudaStreamCreateWithFlags(&pipe->stream.copy_cpu,      cudaStreamNonBlocking) ||
       cudaStreamCreateWithFlags(&pipe->stream.data_write,    cudaStreamNonBlocking)){
        cudaError = cudaGetLastError();
        fprintf(stderr, "Cannot create CUDA stream on selected device! %s (%d)\n",
                        cudaGetErrorString(cudaError),
                        (int)cudaError);
        fip_pipe_cuda_stream_destroy(pipe);
    }

    return cudaError;
}

static cudaError_t   fip_pipe_cuda_stream_sync               (fip_pipe_cuda_state*     pipe){
    cudaStreamSynchronize(pipe->stream.data_read);
    cudaStreamSynchronize(pipe->stream.copy_gpu);
    cudaStreamSynchronize(pipe->stream.gridding);
    cudaStreamSynchronize(pipe->stream.fft);
    cudaStreamSynchronize(pipe->stream.interpolation);
    cudaStreamSynchronize(pipe->stream.tlisi);
    cudaStreamSynchronize(pipe->stream.copy_cpu);
    cudaStreamSynchronize(pipe->stream.data_write);

    return cudaSuccess;
}

static cudaError_t   fip_pipe_cuda_event_destroy             (fip_pipe_cuda_state*     pipe){
    size_t t, i;

    cudaEventDestroy(pipe->events.pipestart);
    cudaEventDestroy(pipe->events.loopstart);
    cudaEventDestroy(pipe->events.loopend);
    cudaEventDestroy(pipe->events.pipeend);
    cudaEventDestroy(pipe->events.pipe1stout);

    for(t=0; t<sizeof(pipe->events.iter) /
               sizeof(pipe->events.iter[0]); t++){
        for(i=ITER_START; i<ITER_NUM_EVENTS; i++){
            cudaEventDestroy(pipe->events.iter[t][i]);
        }
    }

    for(i=0; i<pipe->ring.depth.vis_bin; i++)
        cudaEventDestroy(pipe->events.ring.vis_pinned[i]);
    for(i=0; i<pipe->ring.depth.vis_bin; i++)
        cudaEventDestroy(pipe->events.ring.vis_gpu[i]);
    for(i=0; i<pipe->ring.depth.transform_gpu; i++)
        cudaEventDestroy(pipe->events.ring.transform_gpu[i]);
    for(i=0; i<pipe->ring.depth.grid; i++)
        cudaEventDestroy(pipe->events.ring.grid_gpu[i]);
    for(i=0; i<pipe->ring.depth.image; i++)
        cudaEventDestroy(pipe->events.ring.image_gpu[i]);
    for(i=0; i<pipe->ring.depth.result; i++)
        cudaEventDestroy(pipe->events.ring.result_gpu[i]);
    for(i=0; i<pipe->ring.depth.result; i++)
        cudaEventDestroy(pipe->events.ring.result_pinned[i]);

    free(pipe->events.ring.vis_pinned);
    free(pipe->events.ring.vis_gpu);
    free(pipe->events.ring.transform_gpu);
    free(pipe->events.ring.grid_gpu);
    free(pipe->events.ring.image_gpu);
    free(pipe->events.ring.result_gpu);
    free(pipe->events.ring.result_pinned);

    pipe->events.ring.vis_pinned    = NULL;
    pipe->events.ring.vis_gpu       = NULL;
    pipe->events.ring.transform_gpu = NULL;
    pipe->events.ring.grid_gpu      = NULL;
    pipe->events.ring.image_gpu     = NULL;
    pipe->events.ring.result_gpu    = NULL;
    pipe->events.ring.result_pinned = NULL;

    return cudaSuccess;
}

static cudaError_t   fip_pipe_cuda_event_create              (fip_pipe_cuda_state*     pipe){
    size_t t, i;

    pipe->events.ring.vis_pinned    = calloc(pipe->ring.depth.vis_bin,       sizeof(cudaEvent_t));
    pipe->events.ring.vis_gpu       = calloc(pipe->ring.depth.vis_bin,       sizeof(cudaEvent_t));
    pipe->events.ring.transform_gpu = calloc(pipe->ring.depth.transform_gpu, sizeof(cudaEvent_t));
    pipe->events.ring.grid_gpu      = calloc(pipe->ring.depth.grid,          sizeof(cudaEvent_t));
    pipe->events.ring.image_gpu     = calloc(pipe->ring.depth.image,         sizeof(cudaEvent_t));
    pipe->events.ring.result_gpu    = calloc(pipe->ring.depth.result,        sizeof(cudaEvent_t));
    pipe->events.ring.result_pinned = calloc(pipe->ring.depth.result,        sizeof(cudaEvent_t));

    if(!pipe->events.ring.vis_pinned    ||
       !pipe->events.ring.vis_gpu       ||
       !pipe->events.ring.transform_gpu ||
       !pipe->events.ring.grid_gpu      ||
       !pipe->events.ring.image_gpu     ||
       !pipe->events.ring.result_gpu    ||
       !pipe->events.ring.result_pinned){
        free(pipe->events.ring.vis_pinned);
        free(pipe->events.ring.vis_gpu);
        free(pipe->events.ring.transform_gpu);
        free(pipe->events.ring.grid_gpu);
        free(pipe->events.ring.image_gpu);
        free(pipe->events.ring.result_gpu);
        free(pipe->events.ring.result_pinned);

        pipe->events.ring.vis_pinned    = NULL;
        pipe->events.ring.vis_gpu       = NULL;
        pipe->events.ring.transform_gpu = NULL;
        pipe->events.ring.grid_gpu      = NULL;
        pipe->events.ring.image_gpu     = NULL;
        pipe->events.ring.result_gpu    = NULL;
        pipe->events.ring.result_pinned = NULL;

        return cudaErrorMemoryAllocation;
    }

    cudaEventCreate(&pipe->events.pipestart);
    cudaEventCreate(&pipe->events.loopstart);
    cudaEventCreate(&pipe->events.loopend);
    cudaEventCreate(&pipe->events.pipeend);
    cudaEventCreate(&pipe->events.pipe1stout);

    for(t=0; t<sizeof(pipe->events.iter) /
               sizeof(pipe->events.iter[0]); t++){
        for(i=ITER_START; i<ITER_NUM_EVENTS; i++){
            cudaEventCreate(&pipe->events.iter[t][i]);
        }
    }

    for(i=0; i<pipe->ring.depth.vis_bin; i++){
        cudaEventCreateWithFlags(&pipe->events.ring.vis_pinned[i],    cudaEventDisableTiming);
        cudaEventRecord         ( pipe->events.ring.vis_pinned[i],    0);
    }
    for(i=0; i<pipe->ring.depth.vis_bin; i++){
        cudaEventCreateWithFlags(&pipe->events.ring.vis_gpu[i],       cudaEventDisableTiming);
        cudaEventRecord         ( pipe->events.ring.vis_gpu[i],       0);
    }
    for(i=0; i<pipe->ring.depth.transform_gpu; i++){
        cudaEventCreateWithFlags(&pipe->events.ring.transform_gpu[i], cudaEventDisableTiming);
        cudaEventRecord         ( pipe->events.ring.transform_gpu[i], 0);
    }
    for(i=0; i<pipe->ring.depth.grid; i++){
        cudaEventCreateWithFlags(&pipe->events.ring.grid_gpu[i],      cudaEventDisableTiming);
        cudaEventRecord         ( pipe->events.ring.grid_gpu[i],      0);
    }
    for(i=0; i<pipe->ring.depth.image; i++){
        cudaEventCreateWithFlags(&pipe->events.ring.image_gpu[i],     cudaEventDisableTiming);
        cudaEventRecord         ( pipe->events.ring.image_gpu[i],     0);
    }
    for(i=0; i<pipe->ring.depth.result; i++){
        cudaEventCreateWithFlags(&pipe->events.ring.result_gpu[i],    cudaEventDisableTiming);
        cudaEventRecord         ( pipe->events.ring.result_gpu[i],    0);
    }
    for(i=0; i<pipe->ring.depth.result; i++){
        cudaEventCreateWithFlags(&pipe->events.ring.result_pinned[i], cudaEventDisableTiming);
        cudaEventRecord         ( pipe->events.ring.result_pinned[i], 0);
    }

    return cudaSuccess;
}

static cudaError_t   fip_pipe_cuda_record                    (fip_pipe_cuda_state*     pipe,
                                                              size_t                   iter,
                                                              fip_pipe_cuda_event      code,
                                                              cudaStream_t             stream,
                                                              int                      flags){
    switch(code){
        case PIPE_START:  return cudaEventRecordWithFlags(pipe->events.pipestart,  stream, flags);
        case LOOP_START:  return cudaEventRecordWithFlags(pipe->events.loopstart,  stream, flags);
        case PIPE_END:    return cudaEventRecordWithFlags(pipe->events.pipeend,    stream, flags);
        case LOOP_END:    return cudaEventRecordWithFlags(pipe->events.loopend,    stream, flags);
        case PIPE_1STOUT: return cudaEventRecordWithFlags(pipe->events.pipe1stout, stream, flags);
        default:
            iter %= sizeof(pipe->events.iter) /
                    sizeof(pipe->events.iter[0]);
            return cudaEventRecordWithFlags(pipe->events.iter[iter][code], stream, flags);
    }
}

static cudaError_t   fip_pipe_cuda_await                     (fip_pipe_cuda_state*     pipe,
                                                              size_t                   iter,
                                                              fip_pipe_cuda_event      code,
                                                              cudaStream_t             stream,
                                                              int                      flags){
    switch(code){
        case PIPE_START:  return cudaStreamWaitEvent(stream, pipe->events.pipestart,  flags);
        case LOOP_START:  return cudaStreamWaitEvent(stream, pipe->events.loopstart,  flags);
        case PIPE_END:    return cudaStreamWaitEvent(stream, pipe->events.pipeend,    flags);
        case LOOP_END:    return cudaStreamWaitEvent(stream, pipe->events.loopend,    flags);
        case PIPE_1STOUT: return cudaStreamWaitEvent(stream, pipe->events.pipe1stout, flags);
        default:
            iter %= sizeof(pipe->events.iter) /
                    sizeof(pipe->events.iter[0]);
            return cudaStreamWaitEvent(stream, pipe->events.iter[iter][code], flags);
    }
}

static cudaError_t   fip_pipe_cuda_sync                      (fip_pipe_cuda_state*     pipe,
                                                              size_t                   iter,
                                                              fip_pipe_cuda_event      code){
    switch(code){
        case PIPE_START:  return cudaEventSynchronize(pipe->events.pipestart);
        case LOOP_START:  return cudaEventSynchronize(pipe->events.loopstart);
        case PIPE_END:    return cudaEventSynchronize(pipe->events.pipeend);
        case LOOP_END:    return cudaEventSynchronize(pipe->events.loopend);
        case PIPE_1STOUT: return cudaEventSynchronize(pipe->events.pipe1stout);
        default:
            iter %= sizeof(pipe->events.iter) /
                    sizeof(pipe->events.iter[0]);
            return cudaEventSynchronize(pipe->events.iter[iter][code]);
    }
}

static cudaError_t   fip_pipe_cuda_lock                      (fip_pipe_cuda_state*     pipe,
                                                              size_t                   iter,
                                                              fip_pipe_cuda_ring       ring,
                                                              cudaStream_t             stream,
                                                              int                      flags){
    switch(ring){
        case RING_VIS_PIN:
            iter %= pipe->ring.depth.vis_bin;
            return cudaStreamWaitEvent(stream, pipe->events.ring.vis_pinned[iter],    flags);
        case RING_VIS_GPU:
            iter %= pipe->ring.depth.vis_bin;
            return cudaStreamWaitEvent(stream, pipe->events.ring.vis_gpu[iter],       flags);
        case RING_XFORM_GPU:
            iter %= pipe->ring.depth.transform_gpu;
            return cudaStreamWaitEvent(stream, pipe->events.ring.transform_gpu[iter], flags);
        case RING_GRID_GPU:
            iter %= pipe->ring.depth.grid;
            return cudaStreamWaitEvent(stream, pipe->events.ring.grid_gpu[iter],      flags);
        case RING_IMAGE_GPU:
            iter %= pipe->ring.depth.image;
            return cudaStreamWaitEvent(stream, pipe->events.ring.image_gpu[iter],     flags);
        case RING_RESULT_GPU:
            iter %= pipe->ring.depth.result;
            return cudaStreamWaitEvent(stream, pipe->events.ring.result_gpu[iter],    flags);
        case RING_RESULT_PIN:
            iter %= pipe->ring.depth.result;
            return cudaStreamWaitEvent(stream, pipe->events.ring.result_pinned[iter], flags);
        default:
            return cudaErrorInvalidValue;
    }
}

static cudaError_t   fip_pipe_cuda_unlock                    (fip_pipe_cuda_state*     pipe,
                                                              size_t                   iter,
                                                              fip_pipe_cuda_ring       ring,
                                                              cudaStream_t             stream,
                                                              int                      flags){
    switch(ring){
        case RING_VIS_PIN:
            iter %= pipe->ring.depth.vis_bin;
            return cudaEventRecordWithFlags(pipe->events.ring.vis_pinned[iter],    stream, flags);
        case RING_VIS_GPU:
            iter %= pipe->ring.depth.vis_bin;
            return cudaEventRecordWithFlags(pipe->events.ring.vis_gpu[iter],       stream, flags);
        case RING_XFORM_GPU:
            iter %= pipe->ring.depth.transform_gpu;
            return cudaEventRecordWithFlags(pipe->events.ring.transform_gpu[iter], stream, flags);
        case RING_GRID_GPU:
            iter %= pipe->ring.depth.grid;
            return cudaEventRecordWithFlags(pipe->events.ring.grid_gpu[iter],      stream, flags);
        case RING_IMAGE_GPU:
            iter %= pipe->ring.depth.image;
            return cudaEventRecordWithFlags(pipe->events.ring.image_gpu[iter],     stream, flags);
        case RING_RESULT_GPU:
            iter %= pipe->ring.depth.result;
            return cudaEventRecordWithFlags(pipe->events.ring.result_gpu[iter],    stream, flags);
        case RING_RESULT_PIN:
            iter %= pipe->ring.depth.result;
            return cudaEventRecordWithFlags(pipe->events.ring.result_pinned[iter], stream, flags);
        default:
            return cudaErrorInvalidValue;
    }
}

static cudaError_t   fip_pipe_cuda_npp_plan                  (fip_pipe_cuda_state*     pipe){
    /**
     * CUDA 12.4+ (NPP 12.2.5.2+) changed the data type for workspace sizes
     * from int to size_t.
     *
     * Use a temporary variable of the appropriate type to receive the result,
     * then promote to size_t.
     */

#if (NPP_VERSION_MAJOR  > 12) || \
    (NPP_VERSION_MAJOR == 12  && NPP_VERSION_MINOR  > 2) || \
    (NPP_VERSION_MAJOR == 12  && NPP_VERSION_MINOR == 2  && NPP_VERSION_PATCH  > 5) || \
    (NPP_VERSION_MAJOR == 12  && NPP_VERSION_MINOR == 2  && NPP_VERSION_PATCH == 5  && NPP_VERSION_BUILD >= 2)
    size_t maxsz = 0;
#else
    int    maxsz = 0;
#endif

    pipe->wrkspc.npp.image_size.height = (int)pipe->param.image_size;
    pipe->wrkspc.npp.image_size.width  = (int)pipe->param.image_size;
    memset(&pipe->wrkspc.npp.ctx, 0, sizeof(pipe->wrkspc.npp.ctx));
    pipe->wrkspc.npp.ctx.nCudaDeviceId                      = pipe->device.ordinal;
    pipe->wrkspc.npp.ctx.nMultiProcessorCount               = pipe->device.props.multiProcessorCount;
    pipe->wrkspc.npp.ctx.nMaxThreadsPerMultiProcessor       = pipe->device.props.maxThreadsPerMultiProcessor;
    pipe->wrkspc.npp.ctx.nMaxThreadsPerBlock                = pipe->device.props.maxThreadsPerBlock;
    pipe->wrkspc.npp.ctx.nSharedMemPerBlock                 = pipe->device.props.sharedMemPerBlock;
    pipe->wrkspc.npp.ctx.nCudaDevAttrComputeCapabilityMajor = pipe->device.props.major;
    pipe->wrkspc.npp.ctx.nCudaDevAttrComputeCapabilityMinor = pipe->device.props.minor;
    pipe->wrkspc.npp.ctx.hStream                            = pipe->stream.interpolation;
    cudaStreamGetFlags(pipe->wrkspc.npp.ctx.hStream, &pipe->wrkspc.npp.ctx.nStreamFlags);
    nppiMaxGetBufferHostSize_32f_C1R_Ctx(pipe->wrkspc.npp.image_size, &maxsz,
                                         pipe->wrkspc.npp.ctx);
    pipe->wrkspc.npp.sz = (size_t)maxsz;

    fip_pipe_cuda_log(pipe, 30,
                      "[Plan] nppiMax_32f_C1R_Ctx()   requires workspace of %6zu bytes!\n",
                      pipe->wrkspc.npp.sz);

    return cudaSuccess;
}

static cufftResult   fip_pipe_cuda_fft_destroy               (fip_pipe_cuda_state*     pipe){
    cufftResult ret = CUFFT_SUCCESS;

    if(pipe->wrkspc.cufft.plan != CUFFT_PLAN_NULL){
        cufftDestroy(pipe->wrkspc.cufft.plan);
        pipe->wrkspc.cufft.plan = CUFFT_PLAN_NULL;
    }

    return ret;
}

static cufftResult   fip_pipe_cuda_fft_plan                  (fip_pipe_cuda_state*     pipe){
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

    if((cufftError = cufftCreate(&pipe->wrkspc.cufft.plan))){
        fprintf(stderr, "Cannot create cuFFT plan! (%d)\n", (int)cufftError);
        return cufftError;
    }
    if((cufftError = cufftSetAutoAllocation(pipe->wrkspc.cufft.plan, 0))){
        fprintf(stderr, "Cannot disable cuFFT auto workspace allocation! (%d)\n", (int)cufftError);
        return cufftError;
    }
    if((cufftError = cufftSetStream(pipe->wrkspc.cufft.plan, pipe->stream.fft))){
        fprintf(stderr, "Cannot assign stream to cuFFT plan! (%d)\n", (int)cufftError);
        fip_pipe_cuda_fft_destroy(pipe);
        return cufftError;
    }
    if((cufftError = cufftMakePlanMany(pipe->wrkspc.cufft.plan, 2, n,
                                       strides, 1, pipe->ring.stride.grid*pipe->param.grid_size,
                                       strides, 1, pipe->ring.stride.grid*pipe->param.grid_size,
                                       CUFFT_C2C, 1, &pipe->wrkspc.cufft.sz))){
        fprintf(stderr, "Cannot make cuFFT plan for grid of size %zu (%d)\n",
                        pipe->param.grid_size, (int)cufftError);
        fip_pipe_cuda_fft_destroy(pipe);
        return cufftError;
    }

    fip_pipe_cuda_log(pipe, 30,
                      "[Plan] cufftExecC2C()          requires workspace of %6zu bytes!\n",
                      pipe->wrkspc.cufft.sz);

    return CUFFT_SUCCESS;
}

static void          fip_pipe_cuda_timings_dump              (fip_pipe_cuda_state*     pipe){
    float  milliseconds=0, ttfo=0, fote=0, pipetime=0;
    double latency         = 0;
    double data_read_wait  = 0, data_read  = 0;
    double copy_gpu_wait   = 0, copy_gpu   = 0;
    double gridding_wait   = 0, gridding   = 0;
    double fft_wait        = 0, fft        = 0;
    double interp_wait     = 0, interp     = 0;
    double tlisi_wait      = 0, tlisi      = 0;
    double copy_cpu_wait   = 0, copy_cpu   = 0;
    double data_write_wait = 0, data_write = 0;
    size_t count = 0, i=0, o=0, s=0, e=0, n=0;
    size_t depth = sizeof(pipe->events.iter)/sizeof(pipe->events.iter[0]);

    /* If logging disabled, early-exit */
    if(pipe->param.verbose < 20)
        return;


    /* Calculate pipe-wide statistics */
    cudaEventElapsedTime(&ttfo,     pipe->events.pipestart,
                                    pipe->events.pipe1stout);
    cudaEventElapsedTime(&fote,     pipe->events.pipe1stout,
                                    pipe->events.pipeend);
    cudaEventElapsedTime(&pipetime, pipe->events.pipestart,
                                    pipe->events.pipeend);


    /**
     * Find the oldest completed iteration in the ring buffer.
     * Count the rest. Quit if fewer than three.
     */

    for(i=0; i<depth; i++){
        if(cudaEventQuery(pipe->events.iter[i][ITER_START]) == cudaSuccess &&
           cudaEventQuery(pipe->events.iter[i][ITER_END])   == cudaSuccess &&
           cudaEventElapsedTime(&milliseconds,
                          pipe->events.iter[i][ITER_START],
                          pipe->events.iter[i][ITER_END])   == cudaSuccess &&
           milliseconds >= 0){
            if(!count++){
                o = i;
            }else{
                cudaEventElapsedTime(&milliseconds, pipe->events.iter[o][ITER_END],
                                                    pipe->events.iter[i][ITER_END]);
                if(milliseconds < 0)
                    o = i;
            }
        }
    }

    if(count < 3)
        goto total;

    s = (o+2+1*count/4) % depth; /* Ignore the first two iterations. */
    e = (s+(count-1)/2) % depth;

    for(i=s, n=0; i!=e; i=(i+1) % depth, n++){
        /* Data read */
        cudaEventElapsedTime(&milliseconds, pipe->events.iter[i][ITER_DATA_READ_PREP],
                                            pipe->events.iter[i][ITER_DATA_READ_READY]);
        data_read_wait  += milliseconds;
        cudaEventElapsedTime(&milliseconds, pipe->events.iter[i][ITER_DATA_READ_READY],
                                            pipe->events.iter[i][ITER_DATA_READ_DONE]);
        data_read       += milliseconds;

        /* Copy GPU */
        cudaEventElapsedTime(&milliseconds, pipe->events.iter[i][ITER_COPY_GPU_PREP],
                                            pipe->events.iter[i][ITER_COPY_GPU_READY]);
        copy_gpu_wait   += milliseconds;
        cudaEventElapsedTime(&milliseconds, pipe->events.iter[i][ITER_COPY_GPU_READY],
                                            pipe->events.iter[i][ITER_COPY_GPU_DONE]);
        copy_gpu        += milliseconds;

        /* Gridding */
        cudaEventElapsedTime(&milliseconds, pipe->events.iter[i][ITER_GRIDDING_PREP],
                                            pipe->events.iter[i][ITER_GRIDDING_READY]);
        gridding_wait   += milliseconds;
        cudaEventElapsedTime(&milliseconds, pipe->events.iter[i][ITER_GRIDDING_READY],
                                            pipe->events.iter[i][ITER_GRIDDING_DONE]);
        gridding        += milliseconds;

        /* FFT */
        cudaEventElapsedTime(&milliseconds, pipe->events.iter[i][ITER_FFT_PREP],
                                            pipe->events.iter[i][ITER_FFT_READY]);
        fft_wait        += milliseconds;
        cudaEventElapsedTime(&milliseconds, pipe->events.iter[i][ITER_FFT_READY],
                                            pipe->events.iter[i][ITER_FFT_DONE]);
        fft             += milliseconds;

        /* Interpolation */
        cudaEventElapsedTime(&milliseconds, pipe->events.iter[i][ITER_INTERP_PREP],
                                            pipe->events.iter[i][ITER_INTERP_READY]);
        interp_wait     += milliseconds;
        cudaEventElapsedTime(&milliseconds, pipe->events.iter[i][ITER_INTERP_READY],
                                            pipe->events.iter[i][ITER_INTERP_DONE]);
        interp          += milliseconds;

        /* tLISI */
        cudaEventElapsedTime(&milliseconds, pipe->events.iter[i][ITER_TLISI_PREP],
                                            pipe->events.iter[i][ITER_TLISI_READY]);
        tlisi_wait      += milliseconds;
        cudaEventElapsedTime(&milliseconds, pipe->events.iter[i][ITER_TLISI_READY],
                                            pipe->events.iter[i][ITER_TLISI_DONE]);
        tlisi           += milliseconds;

        /* Copy CPU */
        cudaEventElapsedTime(&milliseconds, pipe->events.iter[i][ITER_COPY_CPU_PREP],
                                            pipe->events.iter[i][ITER_COPY_CPU_READY]);
        copy_cpu_wait   += milliseconds;
        cudaEventElapsedTime(&milliseconds, pipe->events.iter[i][ITER_COPY_CPU_READY],
                                            pipe->events.iter[i][ITER_COPY_CPU_DONE]);
        copy_cpu        += milliseconds;

        /* Data Write */
        cudaEventElapsedTime(&milliseconds, pipe->events.iter[i][ITER_DATA_WRITE_PREP],
                                            pipe->events.iter[i][ITER_DATA_WRITE_READY]);
        data_write_wait += milliseconds;
        cudaEventElapsedTime(&milliseconds, pipe->events.iter[i][ITER_DATA_WRITE_READY],
                                            pipe->events.iter[i][ITER_DATA_WRITE_DONE]);
        data_write      += milliseconds;


        /* Whole iteration */
        cudaEventElapsedTime(&milliseconds, pipe->events.iter[i][ITER_START],
                                            pipe->events.iter[i][ITER_END]);
        latency    += milliseconds;
    }

    printf("[Timing]\n");
    printf("[Timing]                               %14s + %14s  U\n", "WAITING", "WORKING");
    printf("[Timing] Average Time (Data Read):     %14.6f + %14.6f ms\n",  data_read_wait/n,  data_read/n);
    printf("[Timing] Average Time (Copy GPU):      %14.6f + %14.6f ms\n",   copy_gpu_wait/n,   copy_gpu/n);
    printf("[Timing] Average Time (Gridding):      %14.6f + %14.6f ms\n",   gridding_wait/n,   gridding/n);
    printf("[Timing] Average Time (FFT):           %14.6f + %14.6f ms\n",        fft_wait/n,        fft/n);
    printf("[Timing] Average Time (Interpolation): %14.6f + %14.6f ms\n",     interp_wait/n,     interp/n);
    printf("[Timing] Average Time (tLISI):         %14.6f + %14.6f ms\n",      tlisi_wait/n,      tlisi/n);
    printf("[Timing] Average Time (Copy GPU):      %14.6f + %14.6f ms\n",   copy_cpu_wait/n,   copy_cpu/n);
    printf("[Timing] Average Time (Data Write):    %14.6f + %14.6f ms\n", data_write_wait/n, data_write/n);
    printf("[Timing]\n");
    printf("[Timing] Average Snapshot Work:        %31.6f ms\n", (data_read+copy_gpu+gridding+fft+
                                                                  interp+tlisi+copy_cpu+data_write)/n);
    printf("[Timing] Average Snapshot Latency:     %31.6f ms\n",  latency / n);
    printf("[Timing]\n");
    printf("[Timing] Time To First Output (TTFO):  %31.6f ms\n", (double)ttfo);
    printf("[Timing] First Output To End  (FOTE):  %31.6f ms\n", (double)fote);
    printf("[Timing]\n");
    total:
    printf("[Timing] TOTAL:                        %31.6f ms\n", (double)pipetime);
}

static cudaError_t   fip_pipe_cuda_mem_free                  (fip_pipe_cuda_state*     pipe){
    cudaFree    (pipe->ring.vis_bin_gpu);
    cudaFree    (pipe->ring.grid_gpu);
    cudaFree    (pipe->ring.image_gpu);
    cudaFree    (pipe->ring.result_gpu);

    /**
     * The following five allocations are packed into one for efficiency purposes.
     *
     *   - pipe->wrkspc.npp.ptr
     *   - pipe->wrkspc.cufft.ptr
     *   - pipe->wrkspc.conv_corr_kernel
     *   - pipe->ring.transform_gpu
     *   - pipe->ring.max_gpu
     *
     * Our allocation arbitrarily places the NPP workspace at offset zero, so just
     * as arbitrarily this is the pointer that must be freed among them (and no other).
     */

    cudaFree    (pipe->wrkspc.npp.ptr);

    cudaFreeHost(pipe->ring.vis_bin_pinned);
    cudaFreeHost(pipe->ring.transform_pinned);
    if(!pipe->param.single_image_mode){
        cudaFreeHost(pipe->ring.result_pinned);
    }else{
        free        (pipe->ring.result_pinned);
    }

    /* Clear pointers */
    pipe->ring.vis_bin_gpu        = NULL;
    pipe->ring.transform_gpu      = NULL;
    pipe->ring.grid_gpu           = NULL;
    pipe->ring.image_gpu          = NULL;
    pipe->ring.result_gpu         = NULL;
    pipe->ring.max_gpu            = NULL;
    pipe->wrkspc.npp.ptr          = NULL;
    pipe->wrkspc.cufft.ptr        = NULL;
    pipe->wrkspc.conv_corr_kernel = NULL;
    pipe->ring.vis_bin_pinned     = NULL;
    pipe->ring.transform_pinned   = NULL;
    pipe->ring.result_pinned      = NULL;

    return cudaSuccess;
}

static cudaError_t   fip_pipe_cuda_mem_alloc_vis_bin_pinned  (fip_pipe_cuda_state*     pipe){
    cudaError_t ret;
    size_t      rows = 2 + pipe->param.num_dimensions;
    ret = cudaMallocHost(&pipe->ring.vis_bin_pinned,
                          pipe->param.num_baselines *
                          pipe->ring.depth.vis_bin  * rows * sizeof(float));
    fip_pipe_cuda_log(pipe, 30, "[Mem] [%14p] * Ring Buffer \"vis_bin_pinned\"\n",
                      pipe->ring.vis_bin_pinned);
    return ret;
}

static cudaError_t   fip_pipe_cuda_mem_alloc_vis_bin_gpu     (fip_pipe_cuda_state*     pipe){
    cudaError_t ret;
    size_t      rows = 2 + pipe->param.num_dimensions;
    pipe->ring.stride.vis_bin = 0;
    ret = cudaMallocPitch(&pipe->ring.vis_bin_gpu,
                          &pipe->ring.stride.vis_bin,
                           pipe->param.num_baselines * sizeof(float),
                           pipe->ring.depth.vis_bin  * rows);
    pipe->ring.stride.vis_bin /= sizeof(float);
    fip_pipe_cuda_log(pipe, 30, "[Mem] [%14p] * Ring Buffer \"vis_bin_gpu\"    (stride %8zu floats)\n",
                      pipe->ring.vis_bin_gpu,
                      pipe->ring.stride.vis_bin);
    return ret;
}

static cudaError_t   fip_pipe_cuda_mem_alloc_transform_pinned(fip_pipe_cuda_state*     pipe){
    cudaError_t ret;
    ret = cudaMallocHost(&pipe->ring.transform_pinned,
                          pipe->ring.depth.vis_bin * 3*3*sizeof(float));
    fip_pipe_cuda_log(pipe, 30, "[Mem] [%14p] * Ring Buffer \"transform_pinned\"\n",
                      pipe->ring.transform_pinned);
    return ret;
}

static cudaError_t   fip_pipe_cuda_mem_alloc_grid_gpu        (fip_pipe_cuda_state*     pipe){
    cudaError_t ret;
    pipe->ring.stride.grid = 0;
    ret = cudaMallocPitch(&pipe->ring.grid_gpu,
                          &pipe->ring.stride.grid,
                           pipe->param.grid_size * sizeof(cuComplex),
                           pipe->param.grid_size * pipe->ring.depth.grid);
    pipe->ring.stride.grid /= sizeof(cuComplex);
    fip_pipe_cuda_log(pipe, 30, "[Mem] [%14p] * Ring Buffer \"grid_gpu\"       (stride %8zu floats)\n",
                      pipe->ring.grid_gpu,
                      pipe->ring.stride.grid);
    return ret;
}

static cudaError_t   fip_pipe_cuda_mem_alloc_image_gpu       (fip_pipe_cuda_state*     pipe){
    cudaError_t ret;
    pipe->ring.stride.image = 0;
    ret = cudaMallocPitch(&pipe->ring.image_gpu,
                          &pipe->ring.stride.image,
                           pipe->param.image_size * sizeof(float),
                           pipe->param.image_size * pipe->ring.depth.image);
    pipe->ring.stride.image /= sizeof(float);
    fip_pipe_cuda_log(pipe, 30, "[Mem] [%14p] * Ring Buffer \"image_gpu\"      (stride %8zu floats)\n",
                      pipe->ring.image_gpu,
                      pipe->ring.stride.image);
    return ret;
}

static cudaError_t   fip_pipe_cuda_mem_alloc_result_gpu      (fip_pipe_cuda_state*     pipe){
    cudaError_t ret;

    pipe->ring.stride.result = 0;
    if(pipe->param.single_image_mode){
        pipe->ring.result_gpu = NULL;
        ret = cudaSuccess;
    }else{
        ret = cudaMallocPitch(&pipe->ring.result_gpu,
                              &pipe->ring.stride.result,
                               pipe->param.unit_num * sizeof(float),
                               pipe->param.unit_num * pipe->ring.depth.result);
        pipe->ring.stride.result /= sizeof(float);

        fip_pipe_cuda_log(pipe, 30, "[Mem] [%14p] * Ring Buffer \"result_gpu\"     (stride %8zu floats)\n",
                          pipe->ring.result_gpu,
                          pipe->ring.stride.result);
    }

    return ret;
}

static cudaError_t   fip_pipe_cuda_mem_alloc_result_pinned   (fip_pipe_cuda_state*     pipe){
    cudaError_t ret;

    if(pipe->param.single_image_mode){
        pipe->ring.result_pinned = malloc(pipe->ring.depth.result *
                                          pipe->param.image_size  *
                                          pipe->param.image_size  * sizeof(float));
        ret = pipe->ring.result_pinned ? cudaSuccess : cudaErrorMemoryAllocation;
    }else{
        ret = cudaMallocHost(&pipe->ring.result_pinned,
                              pipe->ring.depth.result *
                              pipe->param.unit_num    *
                              pipe->param.unit_num    * sizeof(float));
    }

    fip_pipe_cuda_log(pipe, 30, "[Mem] [%14p] * Ring Buffer \"result_pinned\"%s\n",
                      pipe->ring.result_pinned,
                      pipe->param.single_image_mode ? " <FORCING CPU+UNPINNED>" : "");

    return ret;
}

static cudaError_t   fip_pipe_cuda_mem_alloc_misc_gpu        (fip_pipe_cuda_state*     pipe){
    cudaError_t cudaError;
    void*  ptr = NULL;
    size_t A   = pipe->device.props.texturePitchAlignment;
    size_t W   = pipe->device.props.warpSize * sizeof(float);
    A          = A<W ? W : A;


    /**
     * We do things a bit differently for transform_gpu, given that it is
     * a fairly small, 3x3 matrix. We decide on the stride first (for
     * efficiency, round this up to the next natural power of 2 (16), and
     * multiply that by the ring depth.
     */

    pipe->ring.stride.transform_gpu = 16;
    size_t transform_gpu_elems = pipe->ring.depth.transform_gpu *
                                 pipe->ring.stride.transform_gpu;

    size_t kernel_taps  = (pipe->param.image_size/2+1);
    size_t sz_npp       = round_up(pipe->wrkspc.npp.sz,                     A);
    size_t sz_cufft     = round_up(pipe->wrkspc.cufft.sz,                   A);
    size_t sz_kernel    = round_up(kernel_taps             * sizeof(float), A);
    size_t sz_transform = round_up(transform_gpu_elems     * sizeof(float), A);
    size_t sz_maxall    = round_up(pipe->ring.depth.image  * sizeof(float), A);

    if(pipe->param.single_image_mode){
        sz_npp    = 0;
        sz_maxall = 0;
    }

    size_t O = 0;
    size_t off_npp       = O; O += sz_npp;
    size_t off_cufft     = O; O += sz_cufft;
    size_t off_kernel    = O; O += sz_kernel;
    size_t off_transform = O; O += sz_transform;
    size_t off_maxall    = O; O += sz_maxall;

    cudaError = cudaMalloc(&ptr, O);
    if(cudaError != cudaSuccess){
        pipe->wrkspc.npp.ptr           = NULL;
        pipe->wrkspc.cufft.ptr         = NULL;
        pipe->wrkspc.conv_corr_kernel  = NULL;
        pipe->ring.transform_gpu       = NULL;
        pipe->ring.max_gpu             = NULL;
    }else{
        pipe->wrkspc.npp.ptr           = (void*)((char*)ptr + off_npp);
        pipe->wrkspc.cufft.ptr         = (void*)((char*)ptr + off_cufft);
        pipe->wrkspc.conv_corr_kernel  = (void*)((char*)ptr + off_kernel);
        pipe->ring.transform_gpu       = (void*)((char*)ptr + off_transform);
        pipe->ring.max_gpu             = (void*)((char*)ptr + off_maxall);

        cufftSetWorkArea(pipe->wrkspc.cufft.plan,
                         pipe->wrkspc.cufft.ptr);

        fip_pipe_cuda_log(pipe, 30,
            "[Mem] [%14p] * Misc Buffer\n"
            "[Mem]                    Minimum internal alignment: %#16zx; (=%zu bytes)\n"
            "[Mem]                    -------------------------------------------------------------------\n"
            "[Mem] [%14p]   * NPP         Workspace: %10zu (+%#10zx; %5zu floats)\n"
            "[Mem] [%14p]   * cuFFT       Workspace: %10zu (+%#10zx; %5zu complex floats)\n"
            "[Mem] [%14p]   * Convolution Kernel:    %10zu (+%#10zx; %5zu floats)\n"
            "[Mem] [%14p]   * Ring Buffer \"transform\": %8zu (+%#10zx; %5zu 3x3 float matrices + pad)\n"
            "[Mem] [%14p]   * Ring Buffer \"maxall\":    %8zu (+%#10zx; %5zu floats)\n"
            "[Mem]                    -------------------------------------------------------------------\n"
            "[Mem]                      Total:               %12zu (+%#10zx)\n",
            ptr, A, A,
            pipe->wrkspc.npp.ptr,          sz_npp,       off_npp,       ceiling_divide(sz_npp,    sizeof(float)),
            pipe->wrkspc.cufft.ptr,        sz_cufft,     off_cufft,     ceiling_divide(sz_cufft,  sizeof(cuComplex)),
            pipe->wrkspc.conv_corr_kernel, sz_kernel,    off_kernel,    kernel_taps,
            pipe->ring.transform_gpu,      sz_transform, off_transform, pipe->ring.depth.transform_gpu,
            pipe->ring.max_gpu,            sz_maxall,    off_maxall,    ceiling_divide(sz_maxall, sizeof(float)),
            O, O
        );
    }
    return cudaError;
}

static cudaError_t   fip_pipe_cuda_mem_alloc_early           (fip_pipe_cuda_state*     pipe){
    cudaError_t cudaError = cudaSuccess;

    if(fip_pipe_cuda_mem_alloc_grid_gpu        (pipe)){
        cudaError = cudaGetLastError();
        fprintf(stderr, "ERROR! Failed to allocate memmory.\n"
                        "CUDA error code: %d; string: %s;\n",
                        (int)cudaError,
                        cudaGetErrorString(cudaError));
        fip_pipe_cuda_mem_free(pipe);
    }

    return cudaError;
}

static cudaError_t   fip_pipe_cuda_mem_alloc_late            (fip_pipe_cuda_state*     pipe){
    cudaError_t cudaError = cudaSuccess;

    if(fip_pipe_cuda_mem_alloc_vis_bin_pinned  (pipe) ||
       fip_pipe_cuda_mem_alloc_vis_bin_gpu     (pipe) ||
       fip_pipe_cuda_mem_alloc_transform_pinned(pipe) ||
       fip_pipe_cuda_mem_alloc_image_gpu       (pipe) ||
       fip_pipe_cuda_mem_alloc_result_gpu      (pipe) ||
       fip_pipe_cuda_mem_alloc_result_pinned   (pipe) ||
       fip_pipe_cuda_mem_alloc_misc_gpu        (pipe)){
        cudaError = cudaGetLastError();
        fprintf(stderr, "ERROR! Failed to allocate memmory.\n"
                        "CUDA error code: %d; string: %s;\n",
                        (int)cudaError,
                        cudaGetErrorString(cudaError));
        fip_pipe_cuda_mem_free(pipe);
    }

    return cudaError;
}

static float*        fip_pipe_cuda_calc_ring_vis_pinned      (fip_pipe_cuda_state*     pipe, size_t i){
    size_t rows = 2 + pipe->param.num_dimensions;
    i %= pipe->ring.depth.vis_bin;
    return (float*)pipe->ring.vis_bin_pinned +
                   pipe->param.num_baselines * rows * i;
}

static cufftComplex* fip_pipe_cuda_calc_ring_vis_gpu         (fip_pipe_cuda_state*     pipe, size_t i){
    size_t rows = 2 + pipe->param.num_dimensions;
    i %= pipe->ring.depth.vis_bin;
    return (cufftComplex*)((float*)pipe->ring.vis_bin_gpu    +
                                   pipe->ring.stride.vis_bin * i * rows);
}

static float*        fip_pipe_cuda_calc_ring_coords_pinned   (fip_pipe_cuda_state*     pipe, size_t i){
    return (float*)fip_pipe_cuda_calc_ring_vis_pinned(pipe, i) + pipe->param.num_baselines*2;
}

static float*        fip_pipe_cuda_calc_ring_coords_gpu      (fip_pipe_cuda_state*     pipe, size_t i){
    return (float*)fip_pipe_cuda_calc_ring_vis_gpu   (pipe, i) + pipe->ring.stride.vis_bin*2;
}

static float       (*fip_pipe_cuda_calc_ring_transform_pinned(fip_pipe_cuda_state*     pipe, size_t i))[3]{
    i %= pipe->ring.depth.vis_bin;
    return (float(*)[3])((float*)pipe->ring.transform_pinned + 3*3*i);
}

static float       (*fip_pipe_cuda_calc_ring_transform_gpu   (fip_pipe_cuda_state*     pipe, size_t i))[3]{
    i %= pipe->ring.depth.transform_gpu;
    return (float(*)[3])((float*)pipe->ring.transform_gpu +
                                 pipe->ring.stride.transform_gpu * i);
}

static const float (*fip_pipe_cuda_calc_ring_transform_gpu_c (fip_pipe_cuda_state*     pipe, size_t i))[3]{
    return (const float(*)[3])fip_pipe_cuda_calc_ring_transform_gpu(pipe, i);
}

static cufftComplex* fip_pipe_cuda_calc_ring_grid_gpu        (fip_pipe_cuda_state*     pipe, size_t i){
    i %= pipe->ring.depth.grid;
    return (cufftComplex*)pipe->ring.grid_gpu    +
                          pipe->param.grid_size  *
                          pipe->ring.stride.grid * i;
}

static float*        fip_pipe_cuda_calc_ring_max_gpu         (fip_pipe_cuda_state*     pipe, size_t i){
    i %= pipe->ring.depth.image;
    return (float*)pipe->ring.max_gpu + i;
}

static float*        fip_pipe_cuda_calc_ring_image_gpu       (fip_pipe_cuda_state*     pipe, size_t i){
    i %= pipe->ring.depth.image;
    return (float*)pipe->ring.image_gpu    +
                   pipe->param.image_size  *
                   pipe->ring.stride.image * i;
}

static float*        fip_pipe_cuda_calc_ring_result_gpu      (fip_pipe_cuda_state*     pipe, size_t i){
    i %= pipe->ring.depth.result;
    return (float*)pipe->ring.result_gpu    +
                   pipe->param.unit_num     *
                   pipe->ring.stride.result * i;
}

static float*        fip_pipe_cuda_calc_ring_result_pinned   (fip_pipe_cuda_state*     pipe, size_t i){
    i %= pipe->ring.depth.result;
    return pipe->param.single_image_mode ?
           (float*)pipe->ring.result_pinned +
                   pipe->param.image_size   *
                   pipe->param.image_size   * i :
           (float*)pipe->ring.result_pinned +
                   pipe->param.unit_num     *
                   pipe->param.unit_num     * i;
}


typedef struct{
    double transform[3][3];

    double tmin;
    double tmax;
    float  max_abs_t3;

    float  span_min;
    float  span_centre;
    float  span_half_range;
    float  span_half_range_true;
    float  span_max;
    float  span_alpha_max;

    float  slab_half_range;
    float  slab_width;
    float  slab_alpha_max;

    int    num_slabs;
    int    num_moments;
} fip_pipe_cuda_cheb_plan;

static void          fip_pipe_cuda_iter_plan_3d              (fip_pipe_cuda_state*     pipe, size_t i,
                                                              fip_pipe_cuda_cheb_plan* cheb){
    int            j;
    const float  (*transform)[3] = (const float(*)[3])fip_pipe_cuda_calc_ring_transform_pinned(pipe, i);
    const float  (*coords)   [3] = (const float(*)[3])fip_pipe_cuda_calc_ring_coords_pinned   (pipe, i);


    /**
     * Maximum |t3| determination.
     */

    fip_matrix_3x3_castf2d(cheb->transform, transform, 0);
    cheb->tmin       =             -0.5 * pipe->param.cell_size * pipe->param.image_size;
    cheb->tmax       = cheb->tmin + 1.0 * pipe->param.cell_size * pipe->param.image_size;
    cheb->max_abs_t3 = calc_max_abs_t3((const double(*)[3])cheb->transform,
                                       cheb->tmin,
                                       cheb->tmax);


    /* Former finish_host_chebyshev_selection() */
    /**
     * r3 range determination.
     *
     * Easy enough to be done on the CPU.
     */

    cheb->span_min = +INFINITY;
    cheb->span_max = -INFINITY;
    for(j=0; j<pipe->param.num_baselines; j++){
        cheb->span_min = fminf(cheb->span_min, coords[j][2]);
        cheb->span_max = fmaxf(cheb->span_max, coords[j][2]);
    }
    cheb->span_centre          = 0.5f * (cheb->span_max+cheb->span_min);
    cheb->span_half_range_true = 0.5f * (cheb->span_max-cheb->span_min);
    cheb->span_half_range      = fmaxf(cheb->span_half_range_true, 1e-6);
    cheb->span_alpha_max       = 2.0 * M_PI * cheb->max_abs_t3 * cheb->span_half_range;


    /* Former make_chebyshev_slab_config() */
    /**
     * Final slab config
     */

    cheb->num_slabs       = (int)fmaxf(1.0, ceilf(cheb->span_alpha_max / pipe->param.target_alpha));
    cheb->slab_half_range = cheb->span_half_range / cheb->num_slabs;
    cheb->slab_width      = cheb->slab_half_range * 2.0f;
    cheb->slab_alpha_max  = cheb->span_alpha_max  / cheb->num_slabs;


    /* Former call to cheb_bucket_error_kernel<<<>>>() and other things. */
    cheb->num_moments     = select_cheb_terms(cheb->slab_alpha_max);
    if(cheb->num_moments < pipe->param.min_chebyshev_moments)
        cheb->num_moments = pipe->param.min_chebyshev_moments;
    if(cheb->num_moments > pipe->param.max_chebyshev_moments)
        cheb->num_moments = pipe->param.max_chebyshev_moments;


    /* Log */
    fip_pipe_cuda_log(pipe, 40,
                      "[Input] 3D Data Summary\n"
                      "[Input]   Span\n"
                      "[Input]        Range:                      %15.10f\n"
                      "[Input]          Min:                        %+14.10f\n"
                      "[Input]          Centre:                     %+14.10f\n"
                      "[Input]           +- Half-Range (true):      %15.10f\n"
                      "[Input]           +- Half-Range (clamped):   %15.10f\n"
                      "[Input]          Max:                        %+14.10f\n"
                      "[Input]        Alpha Max:                  %15f\n"
                      "[Input]\n"
                      "[Input]   Target Alpha:                    %15f\n"
                      "[Input]\n"
                      "[Input]   Slab\n"
                      "[Input]        Alpha Max:                  %15f\n"
                      "[Input]        Half-Range (clamped):       %15.10f\n"
                      "[Input]        Count (N_Slab):             %15d\n"
                      "[Input]\n"
                      "[Input]   Selected Moment Count   (K):     %15d\n"
                      "[Input]   # Reconstructions (N_Slab * K):  %15d\n",
                      (double)cheb->span_max-cheb->span_min,
                      (double)cheb->span_min,
                      (double)cheb->span_centre,
                      (double)cheb->span_half_range_true,
                      (double)cheb->span_half_range,
                      (double)cheb->span_max,
                      (double)cheb->span_alpha_max,
                      (double)pipe->param.target_alpha,
                      (double)cheb->slab_alpha_max,
                      (double)cheb->slab_half_range,
                      (int)   cheb->num_slabs,
                      (int)   cheb->num_moments,
                      (int)   cheb->num_slabs * cheb->num_moments);
}

static void          fip_pipe_cuda_slab_params_3d            (fip_pipe_cuda_cheb_plan* cheb,
                                                              int                      slab_idx,
                                                              float*                   slab_min,
                                                              float*                   slab_centre,
                                                              float*                   slab_max){
    /**
     * The gridding kernels use slab_min (>=, inclusive) and slab_max (<, exclusive)
     * comparisons to rapidly filter out visibilities not a member of the slab.
     *
     * Calculate the slab_min, slab_centre and slab_max bounds with 2i+0, +1, +2
     * integer multipliers respectively of the quantity
     *
     *     slab_half_range_true = span_half_range_true / num_slabs
     *
     * in order to ensure that slab_max at iteration i+1 agrees exactly with
     * slab_min at iteration i+1.
     *
     * Special handling:
     *
     *   - For the first slab, set lower bound of -INFINITY.
     *   - For the last  slab, set upper bound of +INFINITY.
     */

    const float slab_hr_true = cheb->span_half_range_true  / cheb->num_slabs;
    const float slab_l       = (2*slab_idx+0)*slab_hr_true + cheb->span_min;
    const float slab_c       = (2*slab_idx+1)*slab_hr_true + cheb->span_min;
    const float slab_h       = (2*slab_idx+2)*slab_hr_true + cheb->span_min;
    *slab_centre = slab_c;
    *slab_min    = slab_idx == 0                 ? -INFINITY : slab_l;
    *slab_max    = slab_idx == cheb->num_slabs-1 ? +INFINITY : slab_h;
}


typedef struct{
    fip_pipe_cuda_state*    pipe;
    void*                   userdata0;
    void*                   userdata1;
    fip_pipe_cuda_input_cb  input_cb;
    fip_pipe_cuda_output_cb output_cb;
    size_t                  input_iter;
    size_t                  output_iter;
} fipe_pipe_cuda_callback_state;

static void          fip_pipe_cuda_stage_data_read           (void* const p){
    fipe_pipe_cuda_callback_state* state = (fipe_pipe_cuda_callback_state*)p;
    fip_pipe_cuda_state*           pipe  = state->pipe;
    size_t                         i     = state->input_iter;
    float                (*transform)[3] = (float(*)[3])fip_pipe_cuda_calc_ring_transform_pinned(pipe, i);

    state->input_cb (state->userdata0,
                     state->userdata1,
                     fip_pipe_cuda_calc_ring_vis_pinned      (pipe, i),
                     fip_pipe_cuda_calc_ring_coords_pinned   (pipe, i),
                     transform,
                     pipe->param.num_baselines,
                     i);

    fip_pipe_cuda_log(pipe, 40,
                      "[Input] Iteration %zu\n"
                      "[Input] Transform Matrix:\n"
                      "[Input]    %14.10f  %14.10f  %14.10f\n"
                      "[Input]    %14.10f  %14.10f  %14.10f\n"
                      "[Input]    %14.10f  %14.10f  %14.10f\n",
                      state->input_iter,
                      (double)transform[0][0], (double)transform[0][1], (double)transform[0][2],
                      (double)transform[1][0], (double)transform[1][1], (double)transform[1][2],
                      (double)transform[2][0], (double)transform[2][1], (double)transform[2][2]);

    state->input_iter++;
}

static void          fip_pipe_cuda_stage_data_write          (void* const p){
    fipe_pipe_cuda_callback_state* state    = (fipe_pipe_cuda_callback_state*)p;
    fip_pipe_cuda_state*           pipe     = state->pipe;
    size_t                         i        = state->output_iter;
    size_t                         u        = pipe->param.single_image_mode ?
                                              pipe->param.image_size        :
                                              pipe->param.unit_num;

    state->output_cb(state->userdata0,
                     state->userdata1,
                     fip_pipe_cuda_calc_ring_result_pinned   (pipe, i),
                     u,
                     i);

    state->output_iter++;
}

static int           fip_pipe_cuda_run_2d                    (fip_pipe_cuda_state*     pipe,
                                                              fip_pipe_cuda_input_cb   callback_input,
                                                              fip_pipe_cuda_output_cb  callback_output,
                                                              void*                    userdata0,
                                                              void*                    userdata1,
                                                              const size_t             snap_start,
                                                              const size_t             snap_end);
static int           fip_pipe_cuda_run_3d                    (fip_pipe_cuda_state*     pipe,
                                                              fip_pipe_cuda_input_cb   callback_input,
                                                              fip_pipe_cuda_output_cb  callback_output,
                                                              void*                    userdata0,
                                                              void*                    userdata1,
                                                              const size_t             snap_start,
                                                              const size_t             snap_end);
static int           fip_pipe_cuda_run_loopend               (fip_pipe_cuda_state*     pipe,
                                                              int                      exitcode);

int                  fip_pipe_cuda_run                       (fip_pipe_cuda_state*     pipe,
                                                              fip_pipe_cuda_input_cb   callback_input,
                                                              fip_pipe_cuda_output_cb  callback_output,
                                                              void*                    userdata0,
                                                              void*                    userdata1,
                                                              const size_t             snap_start,
                                                              const size_t             snap_end){
    /**
     * Select device and query its properties.
     * Plan memory allocations, but do not carry them out yet.
     * Plan CUDA kernel launch parameters.
     */

    if(fip_pipe_cuda_device_select(pipe))
        return -1;
    if(fip_pipe_cuda_mem_plan(pipe))
        return -1;
    if(fip_pipe_cuda_launch_plan(pipe))
        return -1;


    /**
     * CUDA Stream & Event creation
     *
     * Also initiate detailed timing here.
     */

    if(fip_pipe_cuda_stream_create(pipe))
        return -1;
    if(fip_pipe_cuda_event_create(pipe))
        return -1;
    if(fip_pipe_cuda_record(pipe, 0, PIPE_START, 0, 0))
        return -1;


    /**
     * NPP & cuFFT planning/context initialization.
     * Ring Buffer memory allocation (early & late).
     *
     * cuFFT requires the stride of the data to calculate a workspace size, but
     * that stride can be obtained only by calling cudaMallocPitched().
     * Therefore it is not possible to compute all memory requirements up front
     * and allocate them in one phase.
     *
     * Instead, do:
     *
     *   1. Plan NPP (no requirements, cheap, fail-fast for NPP);
     *   2. Early-stage memory allocation where only the grid ring-buffer is allocated;
     *   3. Plan the FFT;
     *   4. Late-stage memory allocation for all other ring-buffers and miscellaneous
     *      other allocations and initializations.
     */

    if(fip_pipe_cuda_npp_plan(pipe))
        return -1;
    if(fip_pipe_cuda_mem_alloc_early(pipe))
        return -1;
    if(fip_pipe_cuda_fft_plan(pipe))
        return -1;
    if(fip_pipe_cuda_mem_alloc_late(pipe))
        return -1;


    /**
     * Select 2D or 3D pipeline.
     */

    if(pipe->param.num_dimensions == 2)
        return fip_pipe_cuda_run_2d(pipe, callback_input, callback_output,
                                          userdata0,      userdata1,
                                          snap_start,     snap_end);
    else
        return fip_pipe_cuda_run_3d(pipe, callback_input, callback_output,
                                          userdata0,      userdata1,
                                          snap_start,     snap_end);
}

static int           fip_pipe_cuda_run_2d                    (fip_pipe_cuda_state*     pipe,
                                                              fip_pipe_cuda_input_cb   callback_input,
                                                              fip_pipe_cuda_output_cb  callback_output,
                                                              void*                    userdata0,
                                                              void*                    userdata1,
                                                              const size_t             snap_start,
                                                              const size_t             snap_end){
    size_t      i;
    const float conv_corr_norm_factor = 2.4937047051153827;

    fipe_pipe_cuda_callback_state pipe_state = {
        pipe,
        userdata0,
        userdata1,
        callback_input,
        callback_output,
        snap_start,
        pipe->param.single_image_mode ? snap_start : snap_start+2,
    };


    /**
     * Main Loop
     *
     * Begin by calculating the coefficients of a convolution kernel that are static
     * for the entire duration of the loop.
     */

    fip_pipe_cuda_record(pipe, 0, LOOP_START, 0, 0);
    fip_cuda_kernel_convkernel  (pipe->launch.Bk,
                                 pipe->launch.Tk, 0,
                                 pipe->stream.interpolation,
                                 pipe->wrkspc.conv_corr_kernel,
                                 pipe->param.image_size,
                                 pipe->param.grid_size,
                                 conv_corr_norm_factor);

    for(i=snap_start; i<snap_end; i++){
        /* Stream data_read */
        fip_pipe_cuda_record    (pipe, i, ITER_START,            pipe->stream.data_read, 0);
        fip_pipe_cuda_await     (pipe, i, ITER_DATA_READ_PREP,   pipe->stream.data_read, 0);
        fip_pipe_cuda_lock      (pipe, i, RING_VIS_PIN,          pipe->stream.data_read, 0);
        fip_pipe_cuda_record    (pipe, i, ITER_DATA_READ_READY,  pipe->stream.data_read, 0);
        fip_pipe_cuda_sync      (pipe, i, ITER_DATA_READ_READY);
        fip_pipe_cuda_stage_data_read(&pipe_state);
        fip_pipe_cuda_record    (pipe, i, ITER_DATA_READ_DONE,   pipe->stream.data_read, 0);


        /* Stream copy_gpu */
        fip_pipe_cuda_await     (pipe, i, ITER_COPY_GPU_PREP,    pipe->stream.copy_gpu, 0);
        fip_pipe_cuda_lock      (pipe, i, RING_VIS_GPU,          pipe->stream.copy_gpu, 0);
        fip_pipe_cuda_lock      (pipe, i, RING_XFORM_GPU,        pipe->stream.copy_gpu, 0);
        fip_pipe_cuda_record    (pipe, i, ITER_COPY_GPU_READY,   pipe->stream.copy_gpu, 0);
        cudaMemcpyAsync         (fip_pipe_cuda_calc_ring_transform_gpu   (pipe, i),
                                 fip_pipe_cuda_calc_ring_transform_pinned(pipe, i),
                                 3            *            3 * sizeof(float),
                                 cudaMemcpyHostToDevice,
                                 pipe->stream.copy_gpu);
        cudaMemcpyAsync         (fip_pipe_cuda_calc_ring_vis_gpu         (pipe, i),
                                 fip_pipe_cuda_calc_ring_vis_pinned      (pipe, i),
                                 pipe->param.num_baselines   * sizeof(cufftComplex),
                                 cudaMemcpyHostToDevice,
                                 pipe->stream.copy_gpu);
        cudaMemcpyAsync         (fip_pipe_cuda_calc_ring_coords_gpu      (pipe, i),
                                 fip_pipe_cuda_calc_ring_coords_pinned   (pipe, i),
                                 pipe->param.num_baselines   *
                                 pipe->param.num_dimensions  * sizeof(float),
                                 cudaMemcpyHostToDevice,
                                 pipe->stream.copy_gpu);
        fip_pipe_cuda_unlock    (pipe, i, RING_VIS_PIN,          pipe->stream.copy_gpu, 0);
        fip_pipe_cuda_record    (pipe, i, ITER_COPY_GPU_DONE,    pipe->stream.copy_gpu, 0);


        /* Stream gridding */
        fip_pipe_cuda_await     (pipe, i, ITER_GRIDDING_PREP,    pipe->stream.gridding, 0);
        fip_pipe_cuda_lock      (pipe, i, RING_GRID_GPU,         pipe->stream.gridding, 0);
        fip_pipe_cuda_record    (pipe, i, ITER_GRIDDING_READY,   pipe->stream.gridding, 0);
        cudaMemsetAsync         (fip_pipe_cuda_calc_ring_grid_gpu        (pipe, i), 0,
                                 pipe->ring.stride.grid *
                                 pipe->param.grid_size  * sizeof(cufftComplex),
                                 pipe->stream.gridding);
        fip_cuda_kernel_gridding(pipe->launch.Bg,
                                 pipe->launch.Tg, 0,
                                 pipe->stream.gridding,
                                 fip_pipe_cuda_calc_ring_grid_gpu        (pipe, i),
                                 fip_pipe_cuda_calc_ring_vis_gpu         (pipe, i), // Vis_real, Vis_imag
                                 fip_pipe_cuda_calc_ring_coords_gpu      (pipe, i), // Bin
                                 fip_pipe_cuda_calc_ring_transform_gpu_c (pipe, i), // V
                                 pipe->ring.stride.grid,
                                 pipe->param.grid_size,
                                 pipe->param.num_baselines,
                                 pipe->param.cell_size * pipe->param.grid_size);
        fip_pipe_cuda_unlock    (pipe, i, RING_VIS_GPU,          pipe->stream.gridding, 0);
        fip_pipe_cuda_record    (pipe, i, ITER_GRIDDING_DONE,    pipe->stream.gridding, 0);


        /* Stream fft */
        fip_pipe_cuda_await     (pipe, i, ITER_FFT_PREP,         pipe->stream.fft, 0);
        fip_pipe_cuda_record    (pipe, i, ITER_FFT_READY,        pipe->stream.fft, 0);
        cufftExecC2C            (pipe->wrkspc.cufft.plan,
                                 fip_pipe_cuda_calc_ring_grid_gpu        (pipe, i),
                                 fip_pipe_cuda_calc_ring_grid_gpu        (pipe, i),
                                 CUFFT_INVERSE);
        fip_pipe_cuda_record    (pipe, i, ITER_FFT_DONE,         pipe->stream.fft, 0);


        /* Stream interpolation */
        fip_pipe_cuda_await     (pipe, i, ITER_INTERP_PREP,      pipe->stream.interpolation, 0);
        fip_pipe_cuda_lock      (pipe, i, RING_IMAGE_GPU,        pipe->stream.interpolation, 0);
        fip_pipe_cuda_record    (pipe, i, ITER_INTERP_READY,     pipe->stream.interpolation, 0);
        cudaMemsetAsync         (fip_pipe_cuda_calc_ring_image_gpu       (pipe, i), 0,
                                 pipe->ring.stride.image *
                                 pipe->param.image_size  * sizeof(float),
                                 pipe->stream.interpolation);
        fip_cuda_kernel_interpcf(pipe->launch.Bs,
                                 pipe->launch.Ts, 0,
                                 pipe->stream.interpolation,
                                 fip_pipe_cuda_calc_ring_image_gpu       (pipe, i),
                                 fip_pipe_cuda_calc_ring_grid_gpu        (pipe, i),
                                 fip_pipe_cuda_calc_ring_transform_gpu_c (pipe, i),
                                 pipe->ring.stride.image,
                                 pipe->param.image_size,
                                 pipe->ring.stride.grid,
                                 pipe->param.grid_size,
                                 pipe->param.cell_size,
                                 pipe->wrkspc.conv_corr_kernel,
                                 conv_corr_norm_factor,
                                 1.0f/pipe->param.num_baselines,
                                 pipe->param.is_signed);
        fip_pipe_cuda_unlock    (pipe, i, RING_XFORM_GPU,        pipe->stream.interpolation, 0);
        fip_pipe_cuda_unlock    (pipe, i, RING_GRID_GPU,         pipe->stream.interpolation, 0);
        if(!pipe->param.single_image_mode){
            nppiMax_32f_C1R_Ctx (fip_pipe_cuda_calc_ring_image_gpu       (pipe, i),
                                 pipe->ring.stride.image * sizeof(float),
                                 pipe->wrkspc.npp.image_size,
                                 (Npp8u*)pipe->wrkspc.npp.ptr,
                                 fip_pipe_cuda_calc_ring_max_gpu         (pipe, i),
                                 pipe->wrkspc.npp.ctx);
        }
        fip_pipe_cuda_record    (pipe, i, ITER_INTERP_DONE,      pipe->stream.interpolation, 0);


        /**
         * Single-Image Mode [UGLY HACK].
         *
         * If we are running in single-image mode, we are copying out one image
         * rather than a tLISI cube, anb breaking out at the first iteration.
         * So use a simplified exit strategy that puts everything left on the
         * "interpolation" stream, and break out.
         */

        if(pipe->param.single_image_mode){
            fip_pipe_cuda_lock  (pipe, i, RING_RESULT_PIN,       pipe->stream.interpolation, 0);
            fip_pipe_cuda_record(pipe, i, ITER_COPY_CPU_READY,   pipe->stream.interpolation, 0);
            cudaMemcpy2DAsync   (fip_pipe_cuda_calc_ring_result_pinned   (pipe, i),
                                 pipe->param.image_size   * sizeof(float),
                                 fip_pipe_cuda_calc_ring_image_gpu       (pipe, i),
                                 pipe->ring.stride.image  * sizeof(float),
                                 pipe->param.image_size   * sizeof(float),
                                 pipe->param.image_size,
                                 cudaMemcpyDeviceToHost,
                                 pipe->stream.interpolation);
            fip_pipe_cuda_unlock(pipe, i, RING_IMAGE_GPU,        pipe->stream.interpolation, 0);
            fip_pipe_cuda_record(pipe, i, ITER_COPY_CPU_DONE,    pipe->stream.interpolation, 0);

            fip_pipe_cuda_await (pipe, i, ITER_DATA_WRITE_PREP,  pipe->stream.interpolation, 0);
            fip_pipe_cuda_record(pipe, i, ITER_DATA_WRITE_READY, pipe->stream.interpolation, 0);
            cudaStreamSynchronize(pipe->stream.interpolation);
            fip_pipe_cuda_stage_data_write(&pipe_state);
            fip_pipe_cuda_unlock(pipe, i, RING_RESULT_PIN,       pipe->stream.interpolation, 0);
            fip_pipe_cuda_record(pipe, i, ITER_DATA_WRITE_DONE,  pipe->stream.interpolation, 0);
            fip_pipe_cuda_record(pipe, i, ITER_END,              pipe->stream.interpolation, 0);
            fip_pipe_cuda_record(pipe, i, PIPE_1STOUT,           pipe->stream.interpolation, 0);
            break;
        }


        /**
         * Decision point:
         *     If fewer than 3 snapshots, we cannot yet proceed with remaining
         *     stages of the processing pipeline.
         */

        if(i < snap_start+2){
            fip_pipe_cuda_record(pipe, i, ITER_END,              pipe->stream.interpolation, 0);
            continue;
        }


        /* Stream tlisi */
        fip_pipe_cuda_await     (pipe, i, ITER_TLISI_PREP,       pipe->stream.tlisi, 0);
        fip_pipe_cuda_lock      (pipe, i, RING_RESULT_GPU,       pipe->stream.tlisi, 0);
        fip_pipe_cuda_record    (pipe, i, ITER_TLISI_READY,      pipe->stream.tlisi, 0);
        fip_cuda_kernel_tlisi   (pipe->launch.Bt,
                                 pipe->launch.Tt,
                                 pipe->launch.St,
                                 pipe->stream.tlisi,
                                 fip_pipe_cuda_calc_ring_result_gpu      (pipe, i),
                                 fip_pipe_cuda_calc_ring_image_gpu       (pipe, i),
                                 fip_pipe_cuda_calc_ring_max_gpu         (pipe, i),
                                 fip_pipe_cuda_calc_ring_image_gpu       (pipe, i-1),
                                 fip_pipe_cuda_calc_ring_max_gpu         (pipe, i-1),
                                 fip_pipe_cuda_calc_ring_image_gpu       (pipe, i-2),
                                 fip_pipe_cuda_calc_ring_max_gpu         (pipe, i-2),
                                 pipe->ring.stride.result,
                                 pipe->ring.stride.image,
                                 pipe->param.image_size,
                                 pipe->param.unit_size,
                                 pipe->param.unit_num,
                                 1e-6,
                                 pipe->param.big_endian);
        fip_pipe_cuda_unlock    (pipe,i-2,RING_IMAGE_GPU,        pipe->stream.tlisi, 0);
        fip_pipe_cuda_record    (pipe, i, ITER_TLISI_DONE,       pipe->stream.tlisi, 0);


        /* Stream copy_cpu */
        fip_pipe_cuda_await     (pipe, i, ITER_COPY_CPU_PREP,    pipe->stream.copy_cpu, 0);
        fip_pipe_cuda_lock      (pipe, i, RING_RESULT_PIN,       pipe->stream.copy_cpu, 0);
        fip_pipe_cuda_record    (pipe, i, ITER_COPY_CPU_READY,   pipe->stream.copy_cpu, 0);
        cudaMemcpy2DAsync       (fip_pipe_cuda_calc_ring_result_pinned   (pipe, i),
                                 pipe->param.unit_num     * sizeof(float),
                                 fip_pipe_cuda_calc_ring_result_gpu      (pipe, i),
                                 pipe->ring.stride.result * sizeof(float),
                                 pipe->param.unit_num     * sizeof(float),
                                 pipe->param.unit_num,
                                 cudaMemcpyDeviceToHost,
                                 pipe->stream.copy_cpu);
        fip_pipe_cuda_unlock    (pipe, i, RING_RESULT_GPU,       pipe->stream.copy_cpu, 0);
        fip_pipe_cuda_record    (pipe, i, ITER_COPY_CPU_DONE,    pipe->stream.copy_cpu, 0);


        /* Stream data_write */
        fip_pipe_cuda_await     (pipe, i, ITER_DATA_WRITE_PREP,  pipe->stream.data_write, 0);
        fip_pipe_cuda_record    (pipe, i, ITER_DATA_WRITE_READY, pipe->stream.data_write, 0);
        cudaLaunchHostFunc      (pipe->stream.data_write,  fip_pipe_cuda_stage_data_write, &pipe_state);
        fip_pipe_cuda_unlock    (pipe, i, RING_RESULT_PIN,       pipe->stream.data_write, 0);
        fip_pipe_cuda_record    (pipe, i, ITER_DATA_WRITE_DONE,  pipe->stream.data_write, 0);
        fip_pipe_cuda_record    (pipe, i, ITER_END,              pipe->stream.data_write, 0);


        /* Record Time-to-First-Output */
        if(i == snap_start+2)
            fip_pipe_cuda_record(pipe, i, PIPE_1STOUT,           pipe->stream.data_write, 0);
    }
    return fip_pipe_cuda_run_loopend(pipe, 0);
}

static int           fip_pipe_cuda_run_3d                    (fip_pipe_cuda_state*     pipe,
                                                              fip_pipe_cuda_input_cb   callback_input,
                                                              fip_pipe_cuda_output_cb  callback_output,
                                                              void*                    userdata0,
                                                              void*                    userdata1,
                                                              const size_t             snap_start,
                                                              const size_t             snap_end){
    size_t      i, g;
    int         j, k;
    const float conv_corr_norm_factor = 2.4937047051153827;

    fip_pipe_cuda_cheb_plan       cheb;
    fipe_pipe_cuda_callback_state pipe_state = {
        pipe,
        userdata0,
        userdata1,
        callback_input,
        callback_output,
        snap_start,
        pipe->param.single_image_mode ? snap_start : snap_start+2,
    };


    /**
     * Main Loop
     *
     * Begin by calculating the coefficients of a convolution kernel that are static
     * for the entire duration of the loop.
     */

    fip_pipe_cuda_record          (pipe, 0, LOOP_START, 0, 0);
    fip_cuda_kernel_convkernel    (pipe->launch.Bk,
                                   pipe->launch.Tk, 0,
                                   pipe->stream.interpolation,
                                   pipe->wrkspc.conv_corr_kernel,
                                   pipe->param.image_size,
                                   pipe->param.grid_size,
                                   conv_corr_norm_factor);

    for(g=0, i=snap_start; i<snap_end; i++){
        /* Stream data_read */
        fip_pipe_cuda_record      (pipe, i, ITER_START,            pipe->stream.data_read, 0);
        fip_pipe_cuda_await       (pipe, i, ITER_DATA_READ_PREP,   pipe->stream.data_read, 0);
        fip_pipe_cuda_lock        (pipe, i, RING_VIS_PIN,          pipe->stream.data_read, 0);
        fip_pipe_cuda_record      (pipe, i, ITER_DATA_READ_READY,  pipe->stream.data_read, 0);
        fip_pipe_cuda_sync        (pipe, i, ITER_DATA_READ_READY);
        fip_pipe_cuda_stage_data_read(&pipe_state);
        fip_pipe_cuda_record      (pipe, i, ITER_DATA_READ_DONE,   pipe->stream.data_read, 0);


        /* Stream copy_gpu */
        fip_pipe_cuda_await       (pipe, i, ITER_COPY_GPU_PREP,    pipe->stream.copy_gpu, 0);
        fip_pipe_cuda_lock        (pipe, i, RING_VIS_GPU,          pipe->stream.copy_gpu, 0);
        fip_pipe_cuda_lock        (pipe, i, RING_XFORM_GPU,        pipe->stream.copy_gpu, 0);
        fip_pipe_cuda_record      (pipe, i, ITER_COPY_GPU_READY,   pipe->stream.copy_gpu, 0);
        cudaMemcpyAsync           (fip_pipe_cuda_calc_ring_transform_gpu   (pipe, i),
                                   fip_pipe_cuda_calc_ring_transform_pinned(pipe, i),
                                   3            *            3 * sizeof(float),
                                   cudaMemcpyHostToDevice,
                                   pipe->stream.copy_gpu);
        cudaMemcpyAsync           (fip_pipe_cuda_calc_ring_vis_gpu         (pipe, i),
                                   fip_pipe_cuda_calc_ring_vis_pinned      (pipe, i),
                                   pipe->param.num_baselines   * sizeof(cufftComplex),
                                   cudaMemcpyHostToDevice,
                                   pipe->stream.copy_gpu);
        cudaMemcpyAsync           (fip_pipe_cuda_calc_ring_coords_gpu      (pipe, i),
                                   fip_pipe_cuda_calc_ring_coords_pinned   (pipe, i),
                                   pipe->param.num_baselines   *
                                   pipe->param.num_dimensions  * sizeof(float),
                                   cudaMemcpyHostToDevice,
                                   pipe->stream.copy_gpu);
        fip_pipe_cuda_iter_plan_3d(pipe, i, &cheb);
        fip_pipe_cuda_unlock      (pipe, i, RING_VIS_PIN,          pipe->stream.copy_gpu, 0);
        fip_pipe_cuda_record      (pipe, i, ITER_COPY_GPU_DONE,    pipe->stream.copy_gpu, 0);


        /**
         * 3D double-nested streaming loop.
         *
         *   - [i][all]            Block streams on the input data of snapshot [i].
         *   - [i][interpolation]  Zero the accumulator for snapshot [i].
         *   - [i][cpu]            Determine slab ranges and number of slabs for snapshot [i].
         *   - foreach(slab):
         *       - foreach(Chebyshev moment):
         *           - [g][gridding]    Grid appropriate visibilities from input data [i].
         *           - [g][fft]         IFFT the grid [g].
         *           - [g][interpolate] Accumulate grid [g]'s data, with appropriate phase
         *                              factors, into the accumulator buffer [i].
         *           - [g][cpu]         Increment g.
         *
         *
         * (*)  IMPORTANT NOTE:
         *
         *      On iteration i, the accumulator buffer is the buffer that will
         *      be used in the FUTURE iteration i+1 for that iteration's image.
         *
         *      We abuse that storage as the accumulator because it is of the
         *      required size (image_size x image_size) and dtype (float), and
         *      because it is guaranteed to be available.
         */

        fip_pipe_cuda_await       (pipe, i, ITER_GRIDDING_PREP,    pipe->stream.gridding,      0);
        fip_pipe_cuda_await       (pipe, i, ITER_GRIDDING_PREP,    pipe->stream.fft,           0);
        fip_pipe_cuda_await       (pipe, i, ITER_GRIDDING_PREP,    pipe->stream.interpolation, 0);
        fip_pipe_cuda_lock        (pipe,i+1,RING_IMAGE_GPU,        pipe->stream.interpolation, 0); // NB: See (*)
        cudaMemsetAsync           (fip_pipe_cuda_calc_ring_image_gpu       (pipe, i+1), 0,
                                   pipe->ring.stride.image *
                                   pipe->param.image_size  * sizeof(float),
                                   pipe->stream.interpolation);
        for(j=0; j<cheb.num_slabs; j++){
            float slab_min, slab_centre, slab_max;
            fip_pipe_cuda_slab_params_3d(&cheb, j, &slab_min, &slab_centre, &slab_max);

            for(k=0; k<cheb.num_moments; k++,g++){
                /* Stream gridding */
                fip_pipe_cuda_lock        (pipe, g, RING_GRID_GPU,         pipe->stream.gridding, 0);
                fip_pipe_cuda_record      (pipe, i, ITER_GRIDDING_READY,   pipe->stream.gridding, 0);
                cudaMemsetAsync           (fip_pipe_cuda_calc_ring_grid_gpu        (pipe, g), 0,
                                           pipe->ring.stride.grid *
                                           pipe->param.grid_size  * sizeof(cufftComplex),
                                           pipe->stream.gridding);
                fip_cuda_kernel_gridding3d(pipe->launch.Bg,
                                           pipe->launch.Tg, 0,
                                           pipe->stream.gridding,
                                           fip_pipe_cuda_calc_ring_grid_gpu        (pipe, g),
                                           fip_pipe_cuda_calc_ring_vis_gpu         (pipe, i), // Vis_real, Vis_imag
                                           fip_pipe_cuda_calc_ring_coords_gpu      (pipe, i), // Bin
                                           fip_pipe_cuda_calc_ring_transform_gpu_c (pipe, i), // V
                                           pipe->ring.stride.grid,
                                           pipe->param.grid_size,
                                           pipe->param.num_baselines,
                                           pipe->param.cell_size * pipe->param.grid_size,
                                           slab_min,
                                           slab_centre,
                                           slab_max,
                                           1.0f/cheb.slab_half_range,
                                           k);
                fip_pipe_cuda_unlock      (pipe, i, RING_VIS_GPU,          pipe->stream.gridding, 0);
                fip_pipe_cuda_record      (pipe, i, ITER_GRIDDING_DONE,    pipe->stream.gridding, 0);


                /* Stream fft */
                fip_pipe_cuda_await       (pipe, i, ITER_FFT_PREP,         pipe->stream.fft, 0);
                fip_pipe_cuda_record      (pipe, i, ITER_FFT_READY,        pipe->stream.fft, 0);
                cufftExecC2C              (pipe->wrkspc.cufft.plan,
                                           fip_pipe_cuda_calc_ring_grid_gpu        (pipe, g),
                                           fip_pipe_cuda_calc_ring_grid_gpu        (pipe, g),
                                           CUFFT_INVERSE);
                fip_pipe_cuda_record      (pipe, g, ITER_FFT_DONE,         pipe->stream.fft, 0);


                /* Stream interpolation (dual-purposed for "accumulate") */
                fip_pipe_cuda_await       (pipe, g, ITER_INTERP_PREP,      pipe->stream.interpolation, 0);
                fip_pipe_cuda_record      (pipe, g, ITER_INTERP_READY,     pipe->stream.interpolation, 0);
                fip_cuda_kernel_accumulate(pipe->launch.Bs,
                                           pipe->launch.Ts, 0,
                                           pipe->stream.interpolation,
                                           fip_pipe_cuda_calc_ring_image_gpu       (pipe, i+1),    // NB: See (*)
                                           fip_pipe_cuda_calc_ring_grid_gpu        (pipe, g),
                                           fip_pipe_cuda_calc_ring_transform_gpu_c (pipe, i),
                                           pipe->ring.stride.image,
                                           pipe->param.image_size,
                                           pipe->ring.stride.grid,
                                           pipe->param.grid_size,
                                           pipe->param.cell_size,
                                           cheb.slab_half_range,
                                           slab_centre,
                                           k);
                fip_pipe_cuda_unlock      (pipe, g, RING_GRID_GPU,         pipe->stream.interpolation, 0);
                fip_pipe_cuda_record      (pipe, g, ITER_INTERP_DONE,      pipe->stream.interpolation, 0);
            }
        }


        /* Stream interpolation */
        fip_pipe_cuda_await       (pipe, i, ITER_INTERP_PREP,      pipe->stream.interpolation, 0);
        fip_pipe_cuda_lock        (pipe, i, RING_IMAGE_GPU,        pipe->stream.interpolation, 0);
        fip_pipe_cuda_record      (pipe, i, ITER_INTERP_READY,     pipe->stream.interpolation, 0);
        cudaMemsetAsync           (fip_pipe_cuda_calc_ring_image_gpu       (pipe, i), 0,
                                   pipe->ring.stride.image *
                                   pipe->param.image_size  * sizeof(float),
                                   pipe->stream.interpolation);
        fip_cuda_kernel_interpf   (pipe->launch.Bs,
                                   pipe->launch.Ts, 0,
                                   pipe->stream.interpolation,
                                   fip_pipe_cuda_calc_ring_image_gpu       (pipe, i),
                                   fip_pipe_cuda_calc_ring_image_gpu       (pipe, i+1),            // NB: See (*)
                                   fip_pipe_cuda_calc_ring_transform_gpu_c (pipe, i),
                                   pipe->ring.stride.image,
                                   pipe->param.image_size,
                                   pipe->ring.stride.image,                                        // NB: See (*)
                                   pipe->param.image_size,                                         // NB: See (*)
                                   pipe->param.cell_size,
                                   pipe->wrkspc.conv_corr_kernel,
                                   conv_corr_norm_factor,
                                   1.0f/pipe->param.num_baselines,
                                   pipe->param.is_signed);
        fip_pipe_cuda_unlock      (pipe, i, RING_XFORM_GPU,        pipe->stream.interpolation, 0);
        fip_pipe_cuda_unlock      (pipe,i+1,RING_IMAGE_GPU,        pipe->stream.interpolation, 0); // NB: See (*)
        if(!pipe->param.single_image_mode){
            nppiMax_32f_C1R_Ctx   (fip_pipe_cuda_calc_ring_image_gpu       (pipe, i),
                                   pipe->ring.stride.image * sizeof(float),
                                   pipe->wrkspc.npp.image_size,
                                   (Npp8u*)pipe->wrkspc.npp.ptr,
                                   fip_pipe_cuda_calc_ring_max_gpu         (pipe, i),
                                   pipe->wrkspc.npp.ctx);
        }
        fip_pipe_cuda_record      (pipe, i, ITER_INTERP_DONE,      pipe->stream.interpolation, 0);


        /**
         * Single-Image Mode [UGLY HACK].
         *
         * If we are running in single-image mode, we are copying out one image
         * rather than a tLISI cube, anb breaking out at the first iteration.
         * So use a simplified exit strategy that puts everything left on the
         * "interpolation" stream, and break out.
         */

        if(pipe->param.single_image_mode){
            fip_pipe_cuda_lock    (pipe, i, RING_RESULT_PIN,       pipe->stream.interpolation, 0);
            fip_pipe_cuda_record  (pipe, i, ITER_COPY_CPU_READY,   pipe->stream.interpolation, 0);
            cudaMemcpy2DAsync     (fip_pipe_cuda_calc_ring_result_pinned   (pipe, i),
                                   pipe->param.image_size   * sizeof(float),
                                   fip_pipe_cuda_calc_ring_image_gpu       (pipe, i),
                                   pipe->ring.stride.image  * sizeof(float),
                                   pipe->param.image_size   * sizeof(float),
                                   pipe->param.image_size,
                                   cudaMemcpyDeviceToHost,
                                   pipe->stream.interpolation);
            fip_pipe_cuda_unlock  (pipe, i, RING_IMAGE_GPU,        pipe->stream.interpolation, 0);
            fip_pipe_cuda_record  (pipe, i, ITER_COPY_CPU_DONE,    pipe->stream.interpolation, 0);

            fip_pipe_cuda_await   (pipe, i, ITER_DATA_WRITE_PREP,  pipe->stream.interpolation, 0);
            fip_pipe_cuda_record  (pipe, i, ITER_DATA_WRITE_READY, pipe->stream.interpolation, 0);
            cudaStreamSynchronize (pipe->stream.interpolation);
            fip_pipe_cuda_stage_data_write(&pipe_state);
            fip_pipe_cuda_unlock  (pipe, i, RING_RESULT_PIN,       pipe->stream.interpolation, 0);
            fip_pipe_cuda_record  (pipe, i, ITER_DATA_WRITE_DONE,  pipe->stream.interpolation, 0);
            fip_pipe_cuda_record  (pipe, i, ITER_END,              pipe->stream.interpolation, 0);
            fip_pipe_cuda_record  (pipe, i, PIPE_1STOUT,           pipe->stream.interpolation, 0);
            break;
        }


        /**
         * Decision point:
         *     If fewer than 3 snapshots, we cannot yet proceed with remaining
         *     stages of the processing pipeline.
         */

        if(i < snap_start+2){
            fip_pipe_cuda_record  (pipe, i, ITER_END,              pipe->stream.interpolation, 0);
            continue;
        }


        /* Stream tlisi */
        fip_pipe_cuda_await       (pipe, i, ITER_TLISI_PREP,       pipe->stream.tlisi, 0);
        fip_pipe_cuda_lock        (pipe, i, RING_RESULT_GPU,       pipe->stream.tlisi, 0);
        fip_pipe_cuda_record      (pipe, i, ITER_TLISI_READY,      pipe->stream.tlisi, 0);
        fip_cuda_kernel_tlisi     (pipe->launch.Bt,
                                   pipe->launch.Tt,
                                   pipe->launch.St,
                                   pipe->stream.tlisi,
                                   fip_pipe_cuda_calc_ring_result_gpu      (pipe, i),
                                   fip_pipe_cuda_calc_ring_image_gpu       (pipe, i),
                                   fip_pipe_cuda_calc_ring_max_gpu         (pipe, i),
                                   fip_pipe_cuda_calc_ring_image_gpu       (pipe, i-1),
                                   fip_pipe_cuda_calc_ring_max_gpu         (pipe, i-1),
                                   fip_pipe_cuda_calc_ring_image_gpu       (pipe, i-2),
                                   fip_pipe_cuda_calc_ring_max_gpu         (pipe, i-2),
                                   pipe->ring.stride.result,
                                   pipe->ring.stride.image,
                                   pipe->param.image_size,
                                   pipe->param.unit_size,
                                   pipe->param.unit_num,
                                   1e-6,
                                   pipe->param.big_endian);
        fip_pipe_cuda_unlock      (pipe,i-2,RING_IMAGE_GPU,        pipe->stream.tlisi, 0);
        fip_pipe_cuda_record      (pipe, i, ITER_TLISI_DONE,       pipe->stream.tlisi, 0);


        /* Stream copy_cpu */
        fip_pipe_cuda_await       (pipe, i, ITER_COPY_CPU_PREP,    pipe->stream.copy_cpu, 0);
        fip_pipe_cuda_lock        (pipe, i, RING_RESULT_PIN,       pipe->stream.copy_cpu, 0);
        fip_pipe_cuda_record      (pipe, i, ITER_COPY_CPU_READY,   pipe->stream.copy_cpu, 0);
        cudaMemcpy2DAsync         (fip_pipe_cuda_calc_ring_result_pinned   (pipe, i),
                                   pipe->param.unit_num     * sizeof(float),
                                   fip_pipe_cuda_calc_ring_result_gpu      (pipe, i),
                                   pipe->ring.stride.result * sizeof(float),
                                   pipe->param.unit_num     * sizeof(float),
                                   pipe->param.unit_num,
                                   cudaMemcpyDeviceToHost,
                                   pipe->stream.copy_cpu);
        fip_pipe_cuda_unlock      (pipe, i, RING_RESULT_GPU,       pipe->stream.copy_cpu, 0);
        fip_pipe_cuda_record      (pipe, i, ITER_COPY_CPU_DONE,    pipe->stream.copy_cpu, 0);


        /* Stream data_write */
        fip_pipe_cuda_await       (pipe, i, ITER_DATA_WRITE_PREP,  pipe->stream.data_write, 0);
        fip_pipe_cuda_record      (pipe, i, ITER_DATA_WRITE_READY, pipe->stream.data_write, 0);
        cudaLaunchHostFunc        (pipe->stream.data_write,  fip_pipe_cuda_stage_data_write, &pipe_state);
        fip_pipe_cuda_unlock      (pipe, i, RING_RESULT_PIN,       pipe->stream.data_write, 0);
        fip_pipe_cuda_record      (pipe, i, ITER_DATA_WRITE_DONE,  pipe->stream.data_write, 0);
        fip_pipe_cuda_record      (pipe, i, ITER_END,              pipe->stream.data_write, 0);


        /* Record Time-to-First-Output */
        if(i == snap_start+2)
            fip_pipe_cuda_record  (pipe, i, PIPE_1STOUT,           pipe->stream.data_write, 0);
    }
    return fip_pipe_cuda_run_loopend(pipe, 0);
}

static int           fip_pipe_cuda_run_loopend               (fip_pipe_cuda_state*     pipe,
                                                              int                      exitcode){
    fip_pipe_cuda_record        (pipe, 0, LOOP_END, pipe->stream.data_write, 0);
    fip_pipe_cuda_stream_sync   (pipe);
    fip_pipe_cuda_fft_destroy   (pipe);
    fip_pipe_cuda_stream_destroy(pipe);
    fip_pipe_cuda_mem_free      (pipe);
    fip_pipe_cuda_record        (pipe, 0, PIPE_END, 0, 0);
    fip_pipe_cuda_sync          (pipe, 0, PIPE_END);
    fip_pipe_cuda_timings_dump  (pipe);
    fip_pipe_cuda_event_destroy (pipe);
    return exitcode;
}
