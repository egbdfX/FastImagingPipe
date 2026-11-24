/* Includes */
#include "fip/matrix_utils.h"



/* Function definitions */
void (fip_matrix_3x3_full)      (double         M[3][3], const double alpha){
    fip_matrix_3x3_full(M, alpha);
}
void (fip_matrix_3x3_fullf)     (float          M[3][3], const float  alpha){
    fip_matrix_3x3_full(M, alpha);
}
void (fip_matrix_3x3_identity)  (double         M[3][3]){
    fip_matrix_3x3_identity(M);
}
void (fip_matrix_3x3_identityf) (float          M[3][3]){
    fip_matrix_3x3_identity(M);
}
void (fip_matrix_3x3_zero)      (double         M[3][3]){
    fip_matrix_3x3_zero(M);
}
void (fip_matrix_3x3_zerof)     (float          M[3][3]){
    fip_matrix_3x3_zero(M);
}
void (fip_matrix_3x3_ones)      (double         M[3][3]){
    fip_matrix_3x3_ones(M);
}
void (fip_matrix_3x3_onesf)     (float          M[3][3]){
    fip_matrix_3x3_ones(M);
}


/**
 * Define the body of the 3x3 copy and cast functions in a macro
 * and "template" it.
 */

#define CAST_BODY(dtype)                                        \
    do{                                                         \
        dtype  s00 = S[0][0], s01 = S[0][1], s02 = S[0][2],     \
               s10 = S[1][0], s11 = S[1][1], s12 = S[1][2],     \
               s20 = S[2][0], s21 = S[2][1], s22 = S[2][2];     \
        switch(op){                                             \
            case 'T':                                           \
            case 't':                                           \
                fip_matrix_3x3_set(D, s00, s10, s20,            \
                                      s01, s11, s21,            \
                                      s02, s12, s22);           \
            break;                                              \
            case '\0':                                          \
            case '0':                                           \
            case 'N':                                           \
            case 'n':                                           \
            default:                                            \
                fip_matrix_3x3_set(D, s00, s01, s02,            \
                                      s10, s11, s12,            \
                                      s20, s21, s22);           \
            break;                                              \
        }                                                       \
    }while(0)

void fip_matrix_3x3_copy        (double         D[3][3],
                                 const double   S[3][3],
                                 int            op){
    CAST_BODY(double);
}
void fip_matrix_3x3_copyf       (float          D[3][3],
                                 const float    S[3][3],
                                 int            op){
    CAST_BODY(float);
}
void fip_matrix_3x3_castf2d     (double         D[3][3],
                                 const float    S[3][3],
                                 int            op){
    CAST_BODY(double);
}
void fip_matrix_3x3_castd2f     (float          D[3][3],
                                 const double   S[3][3],
                                 int            op){
    CAST_BODY(float);
}

#undef  CAST_BODY
