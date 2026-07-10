/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3287
 * Dataset record id: teacher::codenet_7ce4723e4b8d4ceb_simple_seed::grounded_direct_v1
 * sample_id: codenet_7ce4723e4b8d4ceb_simple_seed
 * split: train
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
int column_majority_sum(const int *s, int n, int m) {
    int sum = 0;
    int term = 0;
    for (int j = 1; j <= m; ++j) {
        for (int i = 1; i <= n; ++i) {
            if (s[i * (m + 1) + j] == 1) {
                term++;
            }
        }
        sum += term > n - term ? term : n - term;
        term = 0;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int column_majority_sum(const int *s, int n, int m)
{
    if (n <= 0 || m <= 0) return 0;

    int sum = 0;
    int term[m];
    for (int j = 0; j < m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - j));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(term + j), vz, vl);
        j += (int)vl;
    }

    const size_t stride = (size_t)m + 1;

    for (int i = 1; i <= n; ++i) {
        const int *row = s + (size_t)i * stride + 1;
        int j = 0;
        while (j < m) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(m - j));

            vint32m1_t vrow = __riscv_vle32_v_i32m1(row + j, vl);

            vint32m1_t vterm = __riscv_vle32_v_i32m1(term + j, vl);
            vbool32_t meq1 = __riscv_vmseq_vx_i32m1_b32(vrow, 1, vl);
            vterm = __riscv_vadd_vx_i32m1_m(meq1, vterm, 1, vl);
            __riscv_vse32_v_i32m1(term + j, vterm, vl);

            j += (int)vl;
        }
    }

    for (int j = 0; j < m; ++j) {
        int t = term[j];
        int other = n - t;
        sum += (t > other) ? t : other;
    }

    return sum;
}
