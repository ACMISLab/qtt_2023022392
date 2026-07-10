/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2223
 * Dataset record id: teacher::codenet_5085f2c2a2b36496_simple_seed::grounded_direct_v1
 * sample_id: codenet_5085f2c2a2b36496_simple_seed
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
void sort(int *restrict a, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = i; j > 0; --j) {
            int left = a[j - 1];
            int right = a[j];
            int swap = left > right;
            a[j - 1] = swap ? right : left;
            a[j] = swap ? left : right;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sort(int *restrict a, int n)
{
    if (n <= 1) {
        return;
    }

    int32_t *base = (int32_t *)a;

    for (int i = 1; i < n; ++i) {
        int32_t key = base[i];
        int insert_pos = i;

        int pos = 0;
        while (pos < i) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(i - pos));
            vint32m1_t vblk = __riscv_vle32_v_i32m1(base + pos, vl);
            vbool32_t gt = __riscv_vmsgt_vx_i32m1_b32(vblk, key, vl);
            long first = __riscv_vfirst_m_b32(gt, vl);
            if (first >= 0) {
                insert_pos = pos + (int)first;
                break;
            }
            pos += (int)vl;
        }

        if (insert_pos == i) {
            continue;
        }

        int count = i - insert_pos;
        int src_end = i - 1;
        int dst_end = i;
        while (count > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)count);
            int chunk = (int)vl;
            int src_start = src_end - chunk + 1;
            int dst_start = dst_end - chunk + 1;

            vint32m1_t v = __riscv_vle32_v_i32m1(base + src_start, vl);
            __riscv_vse32_v_i32m1(base + dst_start, v, vl);

            src_end -= chunk;
            dst_end -= chunk;
            count -= chunk;
        }

        base[insert_pos] = key;
    }
}
