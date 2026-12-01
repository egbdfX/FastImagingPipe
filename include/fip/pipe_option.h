/* Include Guard */
#ifndef INCLUDE_FIP_PIPE_OPTIONS_H
#define INCLUDE_FIP_PIPE_OPTIONS_H


/**
 * Enum of options that can be set on the FIP pipeline object.
 *
 * Every enumerator is followed by the C type of the option in
 * a comment.
 */

enum fip_pipe_option{
    FIP_PIPE_OPT_VERBOSITY_LEVEL,         /* int      (0, 10, 20, ...) */
    FIP_PIPE_OPT_SINGLE_IMAGE_MODE,       /* int      (Boolean: 0=pipe,    !0=image) */
    FIP_PIPE_OPT_GPU_ORDINAL,             /* char*  */
    FIP_PIPE_OPT_NUM_BASELINES,           /* size_t */
    FIP_PIPE_OPT_IMAGE_SIZE,              /* size_t */
    FIP_PIPE_OPT_CELL_SIZE,               /* float  */
    FIP_PIPE_OPT_UNIT_SIZE,               /* size_t */
    FIP_PIPE_OPT_UNIT_NUM,                /* size_t */
    FIP_PIPE_OPT_NUM_DIMENSIONS,          /* int      (2 or 3) */
    FIP_PIPE_OPT_MIN_CHEBYSHEV_MOMENTS,   /* int      (1+, Default K_min=8)  */
    FIP_PIPE_OPT_MAX_CHEBYSHEV_MOMENTS,   /* int      (1+, Default K_max=32) */
    FIP_PIPE_OPT_TARGET_ERROR,            /* float    (Default: 1e-2)  */
    FIP_PIPE_OPT_TARGET_ALPHA,            /* int      (Default: 10)  */
    FIP_PIPE_OPT_SIGNED,                  /* int      (Boolean: 0=use abs, !0=no abs) */
    FIP_PIPE_OPT_BIG_ENDIAN,              /* int      (Boolean: 0=LE,      !0=BE) */
    FIP_PIPE_OPT_MAX                      /* (All enumerators are below this one) */
};

typedef enum fip_pipe_option fip_pipe_option;


/* End Include Guard */
#endif
