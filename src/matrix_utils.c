/* Includes */
#include <math.h>
#include "fip/matrix_utils.h"



/* Function definitions */
static inline void normalize3(double* v0, double* v1, double* v2){
    double r0 = *v0, r1 = *v1, r2 = *v2;
    double rn = hypot(hypot(r0, r1), r2);
    if(rn > 0.0){
        *v0 = r0 / rn;
        *v1 = r1 / rn;
        *v2 = r2 / rn;
    }
}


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


void fip_matrix_3x3_svd         (double         Vt[3][3],
                                 const double   M [3][3],
                                 const double   tolerance,
                                 const int      max_iters){
    const double TOL = tolerance > 0 ? tolerance : 1e-10;
    const int    NIT = max_iters > 0 ? max_iters : 32;

    int    i, p, q, k, r;
    double max_offdiag, a01, a02, a12;
    double diag_scale;
    double app, aqq, apq, akp, akq, new_akp, new_akq;
    double tau, t, c, s;
    double vip, viq;
    double ev0, ev1, ev2, evt, rt;



    /**
     * Copy M to private storage that is mutated in-place.
     * Enforce symmetry by copying uppper triangle ('U').
     * If m is zero, force identity matrix.
     */

    double m[3][3] = {{M[0][0], M[0][1], M[0][2]},
                      {M[0][1], M[1][1], M[1][2]},
                      {M[0][2], M[1][2], M[2][2]}};

    if(m[0][1]==0.0 && m[1][2]==0.0 && m[0][2]==0.0 &&
       m[0][0]==0.0 && m[1][1]==0.0 && m[2][2]==0.0)
       m[0][0]       = m[1][1]       = m[2][2] = 1.0;


    /**
     * Jacobi iterations. Perform Givens rotations until off-diagonal values
     * are "small-enough" or max iteration count reached.
     */

    fip_matrix_3x3_identity(Vt);
    for(i=0; i<NIT; i++){
        a01 = fabs(m[0][1]);
        a02 = fabs(m[0][2]);
        a12 = fabs(m[1][2]);

        p=0, q=1, max_offdiag=a01;
        if(a02 > max_offdiag)
            p=0, q=2, max_offdiag=a02;
        if(a12 > max_offdiag)
            p=1, q=2, max_offdiag=a12;

        diag_scale = fmax(1.0,
                     fmax(fabs(m[0][0]),
                     fmax(fabs(m[1][1]),
                          fabs(m[2][2]))));

        if(max_offdiag <= TOL*diag_scale)
            break;

        app = m[p][p];
        aqq = m[q][q];
        apq = m[p][q];
        tau = (aqq-app) / (2.0f*apq);
        t   = copysign(1.0, tau) / (fabs(tau) + sqrt(1.0 + tau*tau));
        c   = 1.0/sqrt(1.0 + t*t);
        s   = t * c;

        for(k=0; k<3; k++){
            if(k!=p && k!=q){
                akp     = m[k][p];
                akq     = m[k][q];
                new_akp = c * akp - s * akq;
                new_akq = s * akp + c * akq;
                m[k][p] = new_akp;
                m[p][k] = new_akp;
                m[k][q] = new_akq;
                m[q][k] = new_akq;
            }
        }

        m[p][p] = c*c*app - 2.0*c*s*apq + s*s*aqq;
        m[q][q] = s*s*app + 2.0*c*s*apq + c*c*aqq;
        m[p][q] = 0.0;
        m[q][p] = 0.0;

        for(r=0; r<3; r++){
            vip      = Vt[p][r];
            viq      = Vt[q][r];
            Vt[p][r] = c*vip - s*viq;
            Vt[q][r] = s*vip + c*viq;
        }
    }


    /**
     * Post-processing.
     *
     * 1. Sort column-eigenvectors in descending order of eigenvalue using
     *    primitive bubble sort. (All sorts are pretty much the same at n=3).
     * 2. Normalize column-eigenvectors.
     * 3. Enforce some astronomy-specific orientation rules on components and handedness.
     */

    /* Sort */
    ev0 = m[0][0];
    ev1 = m[1][1];
    ev2 = m[2][2];

    #define SWAP3(va, vb, vt) do{vt=va; va=vb; vb=vt;}while(0)
    #define SWAPC(a, b)                        \
        do{                                    \
            for(i=0;i<3;i++){                  \
                SWAP3(Vt[a][i], Vt[b][i], rt); \
            }                                  \
            SWAP3(ev##a, ev##b, evt);          \
        }while(0)
    #define BUBBLE(a, b)       \
        do{                    \
            if(ev##a < ev##b){ \
                SWAPC(a, b);   \
            }                  \
        }while(0)

    BUBBLE(0, 1);
    BUBBLE(1, 2);
    BUBBLE(0, 1);

    #undef  SWAP3
    #undef  SWAPC
    #undef  BUBBLE

    /* Normalize rows. */
    for(i=0;i<3;i++)
        normalize3(&Vt[i][0], &Vt[i][1], &Vt[i][2]);

    /* Orient row 0 in canonical astronomical orientation.
     * Then, force row 2 non-zero and right-handed relative to row 0 and 1. */
    if(Vt[0][0] < 0){
        Vt[0][0] = -Vt[0][0];
        Vt[0][1] = -Vt[0][1];
        Vt[0][2] = -Vt[0][2];
    }
    Vt[2][0] = Vt[0][1]*Vt[1][2] - Vt[0][2]*Vt[1][1];
    Vt[2][1] = Vt[0][2]*Vt[1][0] - Vt[0][0]*Vt[1][2];
    Vt[2][2] = Vt[0][0]*Vt[1][1] - Vt[0][1]*Vt[1][0];
    normalize3(&Vt[2][0], &Vt[2][1], &Vt[2][2]);
}
