/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2144
 * Dataset record id: teacher::codenet_4dc53d46bdd24267_simple_seed::grounded_direct_v1
 * sample_id: codenet_4dc53d46bdd24267_simple_seed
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
int game(int n, int p, int *restrict can) {
    int x = p;
    int result = -1;
    while (result < 0) {
        for (int i = 0; i < n && result < 0; ++i) {
            int c = can[i];
            int take = (p == 0);
            p = take ? c : (p - 1);
            can[i] = take ? 0 : (c + 1);
            result = (x == can[i]) ? i : -1;
        }
    }
    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int game(int n, int p, int *restrict can)
{
    int x = p;
    int result = -1;

    while (result < 0) {
        for (int i = 0; i < n && result < 0; ) {
            if (p == 0) {
                int c = can[i];
                p = c;
                can[i] = 0;
                result = (x == 0) ? i : -1;
                ++i;
                continue;
            }

            int remaining = n - i;
            int avl = remaining;
            if (p > 0 && p < avl) avl = p;

            size_t vl = __riscv_vsetvl_e32m1((size_t)avl);

            vint32m1_t vc = __riscv_vle32_v_i32m1((const int32_t *)(can + i), vl);
            vint32m1_t vnew = __riscv_vadd_vx_i32m1(vc, 1, vl);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vnew, x, vl);
            long found = __riscv_vfirst_m_b32(meq, vl);

            if (found >= 0) {
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vbool32_t m_keep = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)(found + 1), vl);
                vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vc, vnew, m_keep, vl);
                __riscv_vse32_v_i32m1((int32_t *)(can + i), vout, vl);

                p -= (int)(found + 1);
                result = i + (int)found;
                i += (int)found + 1;
            } else {
                __riscv_vse32_v_i32m1((int32_t *)(can + i), vnew, vl);
                p -= (int)vl;
                i += (int)vl;
            }
        }
    }

    return result;
}
