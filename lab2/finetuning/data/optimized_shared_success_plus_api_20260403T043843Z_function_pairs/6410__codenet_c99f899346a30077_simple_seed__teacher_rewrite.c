/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6410
 * Dataset record id: teacher::codenet_c99f899346a30077_simple_seed::skeleton_first_v1
 * sample_id: codenet_c99f899346a30077_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_fp
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
double path_distance2(const double *x, const double *y, const int *sequence, int n){
    double sum=0.0;
    if(n<2) return 0.0;
    for(int i=0;i<n-1;i++){
        int a=sequence[i],b=sequence[i+1];
        double dx=x[a]-x[b];
        double dy=y[a]-y[b];
        sum+=dx*dx+dy*dy;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double path_distance2(const double *x, const double *y, const int *sequence, int n)
{
    if (n < 2) return 0.0;

    const int m = n - 1;
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)m);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int i = 0; i < m; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(m - i));

        vint32mf2_t idxa_i32 = __riscv_vle32_v_i32mf2((const int32_t *)(sequence + i), vl);
        vint32mf2_t idxb_i32 = __riscv_vle32_v_i32mf2((const int32_t *)(sequence + i + 1), vl);

        vuint32mf2_t offa = __riscv_vreinterpret_v_i32mf2_u32mf2(idxa_i32);
        vuint32mf2_t offb = __riscv_vreinterpret_v_i32mf2_u32mf2(idxb_i32);
        offa = __riscv_vmul_vx_u32mf2(offa, (uint32_t)sizeof(double), vl);
        offb = __riscv_vmul_vx_u32mf2(offb, (uint32_t)sizeof(double), vl);

        vfloat64m1_t xa = __riscv_vluxei32_v_f64m1(x, offa, vl);
        vfloat64m1_t xb = __riscv_vluxei32_v_f64m1(x, offb, vl);
        vfloat64m1_t ya = __riscv_vluxei32_v_f64m1(y, offa, vl);
        vfloat64m1_t yb = __riscv_vluxei32_v_f64m1(y, offb, vl);

        vfloat64m1_t dx = __riscv_vfsub_vv_f64m1(xa, xb, vl);
        vfloat64m1_t dy = __riscv_vfsub_vv_f64m1(ya, yb, vl);
        vfloat64m1_t seg = __riscv_vfadd_vv_f64m1(__riscv_vfmul_vv_f64m1(dx, dx, vl),
                                                  __riscv_vfmul_vv_f64m1(dy, dy, vl), vl);

        vacc = __riscv_vfadd_vv_f64m1_tu(vacc, vacc, seg, vl);
        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    return __riscv_vfmv_f_s_f64m1_f64(__riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax));
}
