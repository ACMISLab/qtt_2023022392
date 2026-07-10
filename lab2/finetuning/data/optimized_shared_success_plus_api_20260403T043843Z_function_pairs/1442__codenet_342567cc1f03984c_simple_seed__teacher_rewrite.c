/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1442
 * Dataset record id: teacher::codenet_342567cc1f03984c_simple_seed::grounded_direct_v1
 * sample_id: codenet_342567cc1f03984c_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int simple_seed_score(int n, int m, const int mapp[n][m]) {
    int sum = 0;
    for (int j = 0; j < m; ++j) {
        int nowsum = 0;
        for (int i = 0; i < n; ++i) {
            if (mapp[i][j] == 0) {
                nowsum++;
            }
        }
        int other = n - nowsum;
        sum += (nowsum > other) ? nowsum : other;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_score(int n, int m, const int mapp[n][m])
{
    if (m <= 0) {
        return 0;
    }

    int sum = 0;

    for (int j = 0; j < m;) {
        unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(m - j));

        vint32m1_t vzero_cnt = __riscv_vmv_v_x_i32m1(0, vl);
        for (int i = 0; i < n; ++i) {
            const int *rowp = &mapp[i][j];
            vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vl);
            vbool32_t mask0 = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
            vzero_cnt = __riscv_vadd_vx_i32m1_m(mask0, vzero_cnt, 1, vl);
        }

        vint32m1_t vother = __riscv_vrsub_vx_i32m1(vzero_cnt, n, vl);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vzero_cnt, vother, vl);

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vmax, vinit, vl);
        sum += __riscv_vmv_x_s_i32m1_i32(vsum);

        j += (int)vl;
    }

    return sum;
}
