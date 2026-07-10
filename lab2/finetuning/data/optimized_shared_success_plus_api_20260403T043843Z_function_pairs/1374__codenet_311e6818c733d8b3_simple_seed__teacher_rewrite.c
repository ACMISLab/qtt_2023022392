/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1374
 * Dataset record id: teacher::codenet_311e6818c733d8b3_simple_seed::grounded_direct_v1
 * sample_id: codenet_311e6818c733d8b3_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_int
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
void relax_step(int *a, int *b, int n, int d, int odd) {
    for (int j = n - 1; j >= d; --j) {
        int av = a[j];
        int ac = a[j - d] + 1;
        a[j] = ac < av ? ac : av;
        int bv = b[j];
        int bc = b[j - d] + 1;
        int bm = bc < bv ? bc : bv;
        b[j] = odd ? bm : bv;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_step(int *a, int *b, int n, int d, int odd)
{
    if (n <= 0) return;

    if (d <= 0) {
        for (int j = n - 1; j >= d; --j) {
            int av = a[j];
            int ac = a[j - d] + 1;
            a[j] = ac < av ? ac : av;
            int bv = b[j];
            int bc = b[j - d] + 1;
            int bm = bc < bv ? bc : bv;
            b[j] = odd ? bm : bv;
        }
        return;
    }

    if (d >= n) return;

    int j = n - 1;

    if (!odd) {
        while (j >= d) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(j - d + 1));
            int start = j - (int)vl + 1;

            vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + start), vl);
            vint32m1_t vap = __riscv_vle32_v_i32m1((const int32_t *)(a + start - d), vl);
            vint32m1_t vac = __riscv_vadd_vx_i32m1(vap, 1, vl);
            vint32m1_t va_out = __riscv_vmin_vv_i32m1(va, vac, vl);
            __riscv_vse32_v_i32m1((int32_t *)(a + start), va_out, vl);

            j = start - 1;
        }
        return;
    }

    while (j >= d) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(j - d + 1));
        int start = j - (int)vl + 1;

        vint32m1_t vbp_old = __riscv_vle32_v_i32m1((const int32_t *)(b + start - d), vl);

        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + start), vl);
        vint32m1_t vap = __riscv_vle32_v_i32m1((const int32_t *)(a + start - d), vl);
        vint32m1_t vac = __riscv_vadd_vx_i32m1(vap, 1, vl);
        vint32m1_t va_out = __riscv_vmin_vv_i32m1(va, vac, vl);
        __riscv_vse32_v_i32m1((int32_t *)(a + start), va_out, vl);

        vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(b + start), vl);
        vint32m1_t vbc = __riscv_vadd_vx_i32m1(vbp_old, 1, vl);
        vint32m1_t vb_out = __riscv_vmin_vv_i32m1(vb, vbc, vl);
        __riscv_vse32_v_i32m1((int32_t *)(b + start), vb_out, vl);

        j = start - 1;
    }
}
