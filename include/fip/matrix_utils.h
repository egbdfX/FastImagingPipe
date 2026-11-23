/* Include Guard */
#ifndef INCLUDE_FIP_MATRIX_UTILS_H
#define INCLUDE_FIP_MATRIX_UTILS_H



/* Includes */
#include "fip/visibility.h"



/* Defines & Macros */
#define fip_matrix_3x3_set(M, m00, m01, m02, m10, m11, m12, m20, m21, m22) \
     do{                                                                   \
         (M)[0][0] = (m00); (M)[0][1] = (m01); (M)[0][2] = (m02);          \
         (M)[1][0] = (m10); (M)[1][1] = (m11); (M)[1][2] = (m12);          \
         (M)[2][0] = (m20); (M)[2][1] = (m21); (M)[2][2] = (m22);          \
     }while(0)
#define fip_matrix_3x3_identity(M)   fip_matrix_3x3_set(M, 1, 0, 0,  \
                                                           0, 1, 0,  \
                                                           0, 0, 1)
#define fip_matrix_3x3_full(M, a)    fip_matrix_3x3_set(M, a, a, a,  \
                                                           a, a, a,  \
                                                           a, a, a)
#define fip_matrix_3x3_zero(M)       fip_matrix_3x3_full(M, 0)
#define fip_matrix_3x3_ones(M)       fip_matrix_3x3_full(M, 1)



/* Extern "C" Guard */
#ifdef __cplusplus
extern "C" {
#endif


/**
 * @brief Generate 3x3 zero-matrix M.
 *
 * @param [out] M  Output matrix.
 */

LIBFIP_PUBLIC
void (fip_matrix_3x3_zero)      (double         M[3][3]);
LIBFIP_PUBLIC
void (fip_matrix_3x3_zerof)     (float          M[3][3]);

/**
 * @brief Generate 3x3 identity-matrix M.
 *
 * @param [out] M  Output matrix.
 */

LIBFIP_PUBLIC
void (fip_matrix_3x3_identity)  (double         M[3][3]);
LIBFIP_PUBLIC
void (fip_matrix_3x3_identityf) (float          M[3][3]);

/**
 * @brief Generate 3x3 all-ones-matrix M.
 *
 * @param [out] M  Output matrix.
 */

LIBFIP_PUBLIC
void (fip_matrix_3x3_ones)      (double         M[3][3]);
LIBFIP_PUBLIC
void (fip_matrix_3x3_onesf)     (float          M[3][3]);

/**
 * @brief Generate 3x3 matrix M filled with scalar alpha.
 *
 * @param [out] M      Output matrix.
 * @param [in]  alpha  Scalar to fill the matrix with.
 */

LIBFIP_PUBLIC
void (fip_matrix_3x3_full)      (double         M[3][3], const double alpha);
LIBFIP_PUBLIC
void (fip_matrix_3x3_fullf)     (float          M[3][3], const float  alpha);



/**
 * In the following copy and cast routines, there is an optional operation code
 * that can be provided.
 *
 * If it is:
 *   - 0, 'N' or 'n': No transpose, plain copy/cast.
 *   - 'T' or 't':    Transpose during copy/cast.
 */

/**
 * @brief Copy 3x3 matrix.
 * 
 * @param [out] D   Destination Matrix
 * @param [in]  S   Source      Matrix
 * @param [in]  op  Operation to apply to the matrix.
 */

LIBFIP_PUBLIC
void fip_matrix_3x3_copy        (double         D[3][3],
                                 const double   S[3][3],
                                 int            op);
LIBFIP_PUBLIC
void fip_matrix_3x3_copyf       (float          D[3][3],
                                 const float    S[3][3],
                                 int            op);

/**
 * @brief Cast 3x3 float matrix to double dtype.
 * 
 * @param [out] D   Destination Matrix
 * @param [in]  S   Source      Matrix
 * @param [in]  op  Operation to apply to the matrix.
 */

LIBFIP_PUBLIC
void fip_matrix_3x3_castf2d     (double         D[3][3],
                                 const float    S[3][3],
                                 int            op);

/**
 * @brief Cast 3x3 double matrix to float dtype.
 * 
 * @param [out] D   Destination Matrix
 * @param [in]  S   Source      Matrix
 * @param [in]  op  Operation to apply to the matrix.
 */

LIBFIP_PUBLIC
void fip_matrix_3x3_castd2f     (float          D[3][3],
                                 const double   S[3][3],
                                 int            op);


/**
 * @brief SVD of 3x3 symmetric real matrix M, returning right eigenvectors (V^T).
 *
 * Returned matrix Vt obeys certain astronomy-specific orientation rules.
 *
 * @param [in,out] Vt          Output right eigenvectors. Must be initialized
 *                             to I (identity matrix). Guaranteed right-handed
 *                             on output and sorted by descending eigenvalue.
 * @param [in]     M           Input covariance matrix. Must be symmetric real.
 * @param [in]     tolerance   Tolerance for iterative method. Default: 1e-10.
 * @param [in]     max_iters   Maximum number of iterations for iterative method.
 *                             (Currently, the internal decomposition uses Jacobi
 *                             iterations). Default: 32.
 */

LIBFIP_PUBLIC
void fip_matrix_3x3_svd           (double         Vt[3][3],
                                   const double   M[3][3],
                                   const double   tolerance,
                                   const int      max_iters);


/* End Extern "C" and Include Guard */
#ifdef __cplusplus
}
#endif
#endif
