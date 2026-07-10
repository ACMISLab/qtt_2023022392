/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4976
 * Dataset record id: teacher::codenet_c2cc3bd0758c465d_simple_seed::grounded_direct_v1
 * sample_id: codenet_c2cc3bd0758c465d_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
int majority_column_score(int n, int r, int c, const int *o) {
    if (n != r) return 0;
    int res = 0;
    for (int i = 0; i < c; ++i) {
        int cnt = 0;
        for (int j = 0; j < r; ++j) {
            cnt += (o[j * c + i] != 0);
        }
        int inv = r - cnt;
        res += (cnt < inv) ? inv : cnt;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int majority_column_score(int n, int r, int c, const int *o)
{
    if (n != r) return 0;

    if (r <= 0 || c <= 0) return 0;

    int res = 0;
    const long byte_stride = (long)c * (long)sizeof(int);

    for (int i = 0; i < c; ++i) {
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)r);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int j = 0;
        while (j < r) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(r - j));
            const int *base = o + (long)j * (long)c + i;
            const vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
            const vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);

            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            const vint32m1_t vone = __riscv_vadc_vxm_i32m1(vzero, 0, m_nz, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vone, vl);

            j += (int)vl;
        }

        (void)__riscv_vsetvl_e32m1(vlmax);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        const vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        const int cnt = __riscv_vmv_x_s_i32m1_i32(vsum);

        const int inv = r - cnt;
        res += (cnt < inv) ? inv : cnt;
    }

    return res;
}
