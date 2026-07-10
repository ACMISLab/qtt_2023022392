/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3845
 * Dataset record id: teacher::codenet_93605bdf5a05e024_simple_seed::grounded_direct_v1
 * sample_id: codenet_93605bdf5a05e024_simple_seed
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
int check_odd_table_hit(int n, const int *table, int max_n, int *memo2) {
    int i;
    if (n == 0) return 0;
    if (memo2[n]) return memo2[n];
    for (i = max_n - 1; i >= 0 && table[i] > n; i--) ;
    if (n % 2 == 1 && i >= 0 && table[i] == n) {
        memo2[n] = 1;
    } else {
        memo2[n] = 0;
    }
    return memo2[n];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check_odd_table_hit(int n, const int *table, int max_n, int *memo2)
{
    if (n == 0) return 0;
    if (memo2[n]) return memo2[n];

    int i = -1;
    int j = max_n;
    if (j > 0) {
        const int32_t n32 = (int32_t)n;
        while (j > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)j);
            int base = j - (int)vl;

            vint32m1_t v =
                __riscv_vle32_v_i32m1((const int32_t *)(table + base), vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vmax =
                __riscv_vmv_v_x_u32m1((uint32_t)(vl - 1), vl);
            vuint32m1_t ridx = __riscv_vsub_vv_u32m1(vmax, vid, vl);
            vint32m1_t vrev = __riscv_vrgather_vv_i32m1(v, ridx, vl);

            vbool32_t m = __riscv_vmsle_vx_i32m1_b32(vrev, n32, vl);
            long pos_rev = __riscv_vfirst_m_b32(m, vl);
            if (pos_rev >= 0) {
                i = base + (int)vl - 1 - (int)pos_rev;
                break;
            }

            j = base;
        }
    }

    int hit = 0;
    if ((n & 1) && i >= 0 && table[i] == n) hit = 1;
    memo2[n] = hit;
    return memo2[n];
}
