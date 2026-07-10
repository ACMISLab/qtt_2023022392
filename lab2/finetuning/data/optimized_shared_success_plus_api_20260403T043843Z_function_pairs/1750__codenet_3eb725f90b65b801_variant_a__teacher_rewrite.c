/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1750
 * Dataset record id: teacher::codenet_3eb725f90b65b801_variant_a::grounded_direct_v1
 * sample_id: codenet_3eb725f90b65b801_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int register_strided_pattern(const int *input, int length, int start, int step,
                             int window, int *pattern_bank, int *hits,
                             int bank_capacity, int *bank_size)
{
    if (!input || !pattern_bank || !hits || !bank_size) {
        return -1;
    }
    if (length <= 0 || window <= 0 || step <= 0 || bank_capacity <= 0) {
        return -1;
    }

    for (int j = 0; j < window; ++j) {
        int idx = start + j * step;
        if (idx < 0 || idx >= length) {
            return -1;
        }
    }

    for (int i = 0; i < *bank_size; ++i) {
        int same = 1;
        int base = i * window;
        for (int j = 0; j < window; ++j) {
            int idx = start + j * step;
            if (pattern_bank[base + j] != input[idx]) {
                same = 0;
                break;
            }
        }
        if (same) {
            hits[i] += 1;
            return i;
        }
    }

    if (*bank_size >= bank_capacity) {
        return -1;
    }

    int insert_at = *bank_size;
    int base = insert_at * window;
    for (int j = 0; j < window; ++j) {
        int idx = start + j * step;
        pattern_bank[base + j] = input[idx];
    }
    hits[insert_at] = 1;
    *bank_size += 1;
    return insert_at;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int register_strided_pattern(const int *input, int length, int start, int step, int window, int *pattern_bank, int *hits, int bank_capacity, int *bank_size)
{
    if (!input || !pattern_bank || !hits || !bank_size) {
        return -1;
    }
    if (length <= 0 || window <= 0 || step <= 0 || bank_capacity <= 0) {
        return -1;
    }

    for (int j = 0; j < window; ++j) {
        int idx = start + j * step;
        if (idx < 0 || idx >= length) {
            return -1;
        }
    }

    long byte_stride = (long)step * (long)sizeof(int);

    for (int i = 0; i < *bank_size; ++i) {
        int same = 1;
        int base = i * window;

        for (int j = 0; j < window; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(window - j));
            const int *src_ptr = input + start + j * step;
            const int *bank_ptr = pattern_bank + base + j;

            vint32m1_t vsrc = __riscv_vlse32_v_i32m1(src_ptr, byte_stride, vl);
            vint32m1_t vbank = __riscv_vle32_v_i32m1(bank_ptr, vl);

            vbool32_t mneq = __riscv_vmsne_vv_i32m1_b32(vsrc, vbank, vl);
            if (__riscv_vfirst_m_b32(mneq, vl) >= 0) {
                same = 0;
                break;
            }
            j += (int)vl;
        }

        if (same) {
            hits[i] += 1;
            return i;
        }
    }

    if (*bank_size >= bank_capacity) {
        return -1;
    }

    int insert_at = *bank_size;
    int base = insert_at * window;

    for (int j = 0; j < window; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(window - j));
        const int *src_ptr = input + start + j * step;
        int *dst_ptr = pattern_bank + base + j;

        vint32m1_t vsrc = __riscv_vlse32_v_i32m1(src_ptr, byte_stride, vl);
        __riscv_vse32_v_i32m1(dst_ptr, vsrc, vl);

        j += (int)vl;
    }

    hits[insert_at] = 1;
    *bank_size += 1;
    return insert_at;
}
