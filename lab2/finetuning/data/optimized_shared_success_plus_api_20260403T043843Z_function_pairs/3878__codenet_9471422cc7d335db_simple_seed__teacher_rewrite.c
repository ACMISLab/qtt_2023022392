/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3878
 * Dataset record id: teacher::codenet_9471422cc7d335db_simple_seed::grounded_direct_v1
 * sample_id: codenet_9471422cc7d335db_simple_seed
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
int find_last_stone_index(int n, int p, int *restrict stones) {
    for (int i = 0; i < 100; ++i) {
        stones[i] = 0;
    }

    int cnt = 0;
    int haveStoneMan = 0;

    while (1) {
        if (p > 0) {
            if (stones[cnt] == 0) {
                haveStoneMan++;
            }
            stones[cnt] += 1;
            p--;
            if (p == 0 && haveStoneMan == 1) {
                return cnt;
            }
        } else {
            if (stones[cnt] > 0) {
                haveStoneMan--;
            }
            p = stones[cnt];
            stones[cnt] = 0;
        }
        cnt = (cnt + 1) % n;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_last_stone_index(int n, int p, int *restrict stones)
{
    for (int i = 0; i < 100; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(100 - i));
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8((int32_t *)(stones + i), vz, vl);
        i += (int)vl;
    }

    int cnt = 0;
    int haveStoneMan = 0;

    while (1) {
        if (p > 0) {
            int remaining = n - cnt;
            int batch = (p < remaining) ? p : remaining;

            int off = 0;
            while (off < batch) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(batch - off));
                int idx = cnt + off;

                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(stones + idx), vl);
                vbool32_t m_zero = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
                haveStoneMan += (int)__riscv_vcpop_m_b32(m_zero, vl);
                v = __riscv_vadd_vx_i32m1(v, 1, vl);
                __riscv_vse32_v_i32m1((int32_t *)(stones + idx), v, vl);

                off += (int)vl;
            }

            p -= batch;
            if (p == 0 && haveStoneMan == 1) {
                return cnt + batch - 1;
            }

            cnt += batch;
            if (cnt == n) {
                cnt = 0;
            }
        } else {
            int v = stones[cnt];
            if (v > 0) {
                haveStoneMan--;
            }
            p = v;
            stones[cnt] = 0;

            cnt++;
            if (cnt == n) {
                cnt = 0;
            }
        }
    }
}
