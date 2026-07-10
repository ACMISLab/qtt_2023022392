/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6880
 * Dataset record id: teacher::codenet_733f5870a7fa5466_simple_seed::grounded_direct_v1
 * sample_id: codenet_733f5870a7fa5466_simple_seed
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
void update_column_balance_score(int x, int n, int m, const int *matrix, int *best)
{
    if (x != n + 1) {
        return;
    }
    int score = 0;
    for (int c = 0; c < m; ++c) {
        int ones = 0;
        for (int r = 0; r < n; ++r) {
            if (*(matrix + r * m + c) == 1) {
                ++ones;
            }
        }
        int zeros = n - ones;
        score += (ones >= zeros) ? ones : zeros;
    }
    if (score > *best) {
        *best = score;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_column_balance_score(int x, int n, int m, const int *matrix, int *best)
{
    if (x != n + 1) {
        return;
    }

    size_t vl_acc = __riscv_vsetvl_e32m1((size_t)m);
    vint32m1_t vscore = __riscv_vmv_v_x_i32m1(0, vl_acc);

    for (int c = 0; c < m;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - c));
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

        for (int r = 0; r < n; ++r) {
            const int32_t *row_ptr = (const int32_t *)(matrix + (size_t)r * (size_t)m + (size_t)c);
            vint32m1_t vrow = __riscv_vle32_v_i32m1(row_ptr, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vrow, vl);
        }

        vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vl);
        vint32m1_t vzeros = __riscv_vsub_vv_i32m1(vn, vacc, vl);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vacc, vzeros, vl);
        vscore = __riscv_vadd_vv_i32m1(vscore, vmax, vl);

        c += (int)vl;
    }

    vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl_acc);
    int score = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vscore, z, vl_acc));

    if (score > *best) {
        *best = score;
    }
}
