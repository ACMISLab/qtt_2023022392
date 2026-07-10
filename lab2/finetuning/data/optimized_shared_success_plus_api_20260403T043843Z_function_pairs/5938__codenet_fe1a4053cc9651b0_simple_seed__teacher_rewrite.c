/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5938
 * Dataset record id: teacher::codenet_fe1a4053cc9651b0_simple_seed::grounded_direct_v1
 * sample_id: codenet_fe1a4053cc9651b0_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void codenet_simple_seed_fp_v1_simple_seed(const int *restrict x, float *restrict out, int n) {
    for (int i = 0; i < n; ++i) {
        unsigned int t = (unsigned int)x[i];
        unsigned int sum = 0;

        sum += t % 10u; t /= 10u;
        sum += t % 10u; t /= 10u;
        sum += t % 10u; t /= 10u;
        sum += t % 10u; t /= 10u;
        sum += t % 10u; t /= 10u;
        sum += t % 10u; t /= 10u;
        sum += t % 10u; t /= 10u;
        sum += t % 10u; t /= 10u;
        sum += t % 10u; t /= 10u;
        sum += t % 10u;

        out[i] = (float)sum / (float)x[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(const int *restrict x, float *restrict out, int n)
{
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(x + i), vl);
        vuint32m1_t t = __riscv_vreinterpret_v_i32m1_u32m1(vx);
        vuint32m1_t sum = __riscv_vmv_v_x_u32m1(0, vl);

        vuint32m1_t d0 = __riscv_vremu_vx_u32m1(t, 10u, vl);
        sum = __riscv_vadd_vv_u32m1(sum, d0, vl);
        t = __riscv_vdivu_vx_u32m1(t, 10u, vl);

        vuint32m1_t d1 = __riscv_vremu_vx_u32m1(t, 10u, vl);
        sum = __riscv_vadd_vv_u32m1(sum, d1, vl);
        t = __riscv_vdivu_vx_u32m1(t, 10u, vl);

        vuint32m1_t d2 = __riscv_vremu_vx_u32m1(t, 10u, vl);
        sum = __riscv_vadd_vv_u32m1(sum, d2, vl);
        t = __riscv_vdivu_vx_u32m1(t, 10u, vl);

        vuint32m1_t d3 = __riscv_vremu_vx_u32m1(t, 10u, vl);
        sum = __riscv_vadd_vv_u32m1(sum, d3, vl);
        t = __riscv_vdivu_vx_u32m1(t, 10u, vl);

        vuint32m1_t d4 = __riscv_vremu_vx_u32m1(t, 10u, vl);
        sum = __riscv_vadd_vv_u32m1(sum, d4, vl);
        t = __riscv_vdivu_vx_u32m1(t, 10u, vl);

        vuint32m1_t d5 = __riscv_vremu_vx_u32m1(t, 10u, vl);
        sum = __riscv_vadd_vv_u32m1(sum, d5, vl);
        t = __riscv_vdivu_vx_u32m1(t, 10u, vl);

        vuint32m1_t d6 = __riscv_vremu_vx_u32m1(t, 10u, vl);
        sum = __riscv_vadd_vv_u32m1(sum, d6, vl);
        t = __riscv_vdivu_vx_u32m1(t, 10u, vl);

        vuint32m1_t d7 = __riscv_vremu_vx_u32m1(t, 10u, vl);
        sum = __riscv_vadd_vv_u32m1(sum, d7, vl);
        t = __riscv_vdivu_vx_u32m1(t, 10u, vl);

        vuint32m1_t d8 = __riscv_vremu_vx_u32m1(t, 10u, vl);
        sum = __riscv_vadd_vv_u32m1(sum, d8, vl);
        t = __riscv_vdivu_vx_u32m1(t, 10u, vl);

        vuint32m1_t d9 = __riscv_vremu_vx_u32m1(t, 10u, vl);
        sum = __riscv_vadd_vv_u32m1(sum, d9, vl);

        vfloat32m1_t vsumf = __riscv_vfcvt_f_xu_v_f32m1(sum, vl);
        vfloat32m1_t vxf = __riscv_vfcvt_f_x_v_f32m1(vx, vl);
        vfloat32m1_t vout = __riscv_vfdiv_vv_f32m1(vsumf, vxf, vl);
        __riscv_vse32_v_f32m1(out + i, vout, vl);
        i += (int)vl;
    }
}
