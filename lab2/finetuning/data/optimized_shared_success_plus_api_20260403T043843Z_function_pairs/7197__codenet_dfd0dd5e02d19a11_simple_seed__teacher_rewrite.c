/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7197
 * Dataset record id: teacher::codenet_dfd0dd5e02d19a11_simple_seed::whitelist_strict_v1
 * sample_id: codenet_dfd0dd5e02d19a11_simple_seed
 * split: val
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
int column_majority_score(const int *ex, int n, int m) {
    int total = 0;
    for (int col = 0; col < m; ++col) {
        int zeros = 0;
        for (int row = 0; row < n; ++row) {
            zeros += (*(ex + row * m + col) == 0);
        }
        int ones = n - zeros;
        total += (zeros > ones) ? zeros : ones;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int column_majority_score(const int *ex, int n, int m)
{
    if (m <= 0 || n <= 0) return 0;

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    int col = 0;
    while (col < m) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - col));
        vint32m1_t vzeros = __riscv_vmv_v_x_i32m1(0, vl);

        const int *base = ex + col;
        for (int row = 0; row < n; ++row) {
            const int32_t *rowp = (const int32_t *)(base + (int64_t)row * (int64_t)m);
            vint32m1_t vrow = __riscv_vle32_v_i32m1(rowp, vl);
            vbool32_t mz = __riscv_vmseq_vx_i32m1_b32(vrow, 0, vl);
            vzeros = __riscv_vadd_vx_i32m1_m(mz, vzeros, 1, vl);
        }

        vint32m1_t vone = __riscv_vrsub_vx_i32m1(vzeros, n, vl);
        vint32m1_t vscore = __riscv_vmax_vv_i32m1(vzeros, vone, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vscore, vl);

        col += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
