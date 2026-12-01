/* Include Guard */
#ifndef INCLUDE_FIP_CUDA_PIPELINE_H
#define INCLUDE_FIP_CUDA_PIPELINE_H



/* Includes */
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include "fip/pipe_option.h"
#include "fip/visibility.h"



/* Extern "C" Guard */
#ifdef __cplusplus
extern "C" {
#endif



/* Struct Forward Declarations */
struct fip_pipe_cuda_state;



/* Typedefs */
typedef struct fip_pipe_cuda_state fip_pipe_cuda_state;

typedef void (*fip_pipe_cuda_input_cb) (void*  userdata0,
                                        void*  userdata1,
                                        void*  visibilities,
                                        float* coords,
                                        float  transform[3][3],
                                        size_t num_baselines,
                                        size_t iter);
typedef void (*fip_pipe_cuda_output_cb)(void*  userdata0,
                                        void*  userdata1,
                                        void*  result,
                                        size_t unit_num,
                                        size_t iter);





/* Function Prototypes */
LIBFIP_PUBLIC
int  fip_pipe_cuda_alloc       (fip_pipe_cuda_state**    pipe_ptr);

LIBFIP_PUBLIC
int  fip_pipe_cuda_set_opt     (fip_pipe_cuda_state*    pipe,
                                fip_pipe_option         opt,
                                void*                   val);
LIBFIP_PUBLIC
int  fip_pipe_cuda_set_opt_int (fip_pipe_cuda_state*    pipe,
                                fip_pipe_option         opt,
                                intmax_t                val);
LIBFIP_PUBLIC
int  fip_pipe_cuda_set_opt_uint(fip_pipe_cuda_state*    pipe,
                                fip_pipe_option         opt,
                                uintmax_t               val);
LIBFIP_PUBLIC
int  fip_pipe_cuda_set_opt_flt (fip_pipe_cuda_state*    pipe,
                                fip_pipe_option         opt,
                                float                   val);
LIBFIP_PUBLIC
int  fip_pipe_cuda_set_opt_dbl (fip_pipe_cuda_state*    pipe,
                                fip_pipe_option         opt,
                                double                  val);
LIBFIP_PUBLIC
int  fip_pipe_cuda_get_opt     (fip_pipe_cuda_state*    pipe,
                                fip_pipe_option         opt,
                                void*                   val);

LIBFIP_PUBLIC
int  fip_pipe_cuda_run         (fip_pipe_cuda_state*     pipe,
                                fip_pipe_cuda_input_cb   callback_input,
                                fip_pipe_cuda_output_cb  callback_output,
                                void*                    userdata0,
                                void*                    userdata1,
                                const size_t             snap_start,
                                const size_t             snap_end);

LIBFIP_PUBLIC
void fip_pipe_cuda_free        (fip_pipe_cuda_state*     pipe);

LIBFIP_PUBLIC
void fip_pipe_cuda_clear       (fip_pipe_cuda_state**    pipe_ptr);



/* End Extern "C" and Include Guard */
#ifdef __cplusplus
}
#endif
#endif
