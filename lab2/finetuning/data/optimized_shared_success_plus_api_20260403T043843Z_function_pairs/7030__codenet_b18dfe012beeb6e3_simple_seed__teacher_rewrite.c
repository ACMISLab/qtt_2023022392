/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7030
 * Dataset record id: teacher::codenet_b18dfe012beeb6e3_simple_seed::grounded_direct_v1
 * sample_id: codenet_b18dfe012beeb6e3_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int column_majority_count(const int *A, int n, int m) {
    int cnt = 0;
    for (int j = 0; j < m; ++j) {
        int tmp = 0;
        for (int i = 0; i < n; ++i) {
            if (A[i * m + j] == 0) {
                ++tmp;
            }
        }
        if (n - tmp > tmp) {
            tmp = n - tmp;
        }
        cnt += tmp;
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int column_majority_count(const int *A, int n, int m)
{
    if (n <= 0 || m <= 0) {
        return 0;
    }

    int cnt = 0;

    for (int jb = 0; jb < m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - jb));

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vzero_counts = __riscv_vmv_v_x_i32m1(0, vl);

        const int *base = A + jb;
        for (int i = 0; i < n; ++i) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(base + (size_t)i * (size_t)m), vl);
            vbool32_t mz = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
            vint32m1_t vinc = __riscv_vmerge_vvm_i32m1(vzero, vone, mz, vl);
            vzero_counts = __riscv_vadd_vv_i32m1(vzero_counts, vinc, vl);
        }

        vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vl);
        vint32m1_t vone_counts = __riscv_vsub_vv_i32m1(vn, vzero_counts, vl);
        vint32m1_t vmaj = __riscv_vmax_vv_i32m1(vzero_counts, vone_counts, vl);

        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vmaj, __riscv_vmv_v_x_i32m1(0, 1), vl);
        int32_t block_sum = 0;
        __riscv_vse32_v_i32m1(&block_sum, vred, 1);
        cnt += (int)block_sum;

        jb += (int)vl;
    }

    return cnt;
}
