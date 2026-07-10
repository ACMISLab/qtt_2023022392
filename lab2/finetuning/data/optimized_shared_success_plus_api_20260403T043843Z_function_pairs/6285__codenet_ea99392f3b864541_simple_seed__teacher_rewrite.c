/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6285
 * Dataset record id: teacher::codenet_ea99392f3b864541_simple_seed::whitelist_strict_v1
 * sample_id: codenet_ea99392f3b864541_simple_seed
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
int find_terminal_index(int current, int index, const int *restrict tokens, int n) {
    if (current != 1) {
        return -1;
    }

    int end = 1;
    for (int i = 0; i < n; ++i) {
        end &= ((i == index) || (tokens[i] == 0));
    }

    return end ? index : -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_terminal_index(int current, int index, const int *restrict tokens, int n)
{
    if (current != 1) {
        return -1;
    }

    const int32_t *t = (const int32_t *)tokens;

    if (n <= 0) {
        return index;
    }

    if ((unsigned)index >= (unsigned)n) {
        for (int i = 0; i < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(t + i, vl);
            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            if (__riscv_vfirst_m_b32(m_nz, vl) >= 0) {
                return -1;
            }
            i += (int)vl;
        }
        return index;
    }

    for (int i = 0; i < index;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(index - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(t + i, vl);
        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        if (__riscv_vfirst_m_b32(m_nz, vl) >= 0) {
            return -1;
        }
        i += (int)vl;
    }

    for (int i = index + 1; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(t + i, vl);
        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        if (__riscv_vfirst_m_b32(m_nz, vl) >= 0) {
            return -1;
        }
        i += (int)vl;
    }

    return index;
}
