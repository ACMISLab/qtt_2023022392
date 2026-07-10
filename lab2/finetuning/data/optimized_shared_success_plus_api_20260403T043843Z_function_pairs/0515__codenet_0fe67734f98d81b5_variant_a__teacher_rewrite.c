/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0515
 * Dataset record id: teacher::codenet_0fe67734f98d81b5_variant_a::grounded_direct_v1
 * sample_id: codenet_0fe67734f98d81b5_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int find_best_strided_subsequence(const int *data, int data_len,
                                  const int *pattern, int pattern_len,
                                  int stride, int max_mismatch)
{
    if (data == 0 || pattern == 0 || data_len <= 0 || pattern_len <= 0 || stride <= 0) {
        return -1;
    }

    int limit = data_len - (pattern_len - 1) * stride;
    if (limit <= 0) {
        return -1;
    }

    int best_index = -1;
    int best_mismatch = pattern_len + 1;
    int best_penalty = 2147483647;

    for (int i = 0; i < limit; ++i) {
        int mismatches = 0;
        int penalty = 0;

        for (int j = 0; j < pattern_len; ++j) {
            int diff = data[i + j * stride] - pattern[j];
            if (diff != 0) {
                ++mismatches;
                if (diff < 0) {
                    diff = -diff;
                }
                penalty += diff;

                if (mismatches > max_mismatch && mismatches > best_mismatch) {
                    break;
                }
            }
        }

        if (mismatches < best_mismatch || (mismatches == best_mismatch && penalty < best_penalty)) {
            best_mismatch = mismatches;
            best_penalty = penalty;
            best_index = i;
        }

        if (mismatches <= max_mismatch) {
            return i;
        }
    }

    return best_index;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_best_strided_subsequence(const int *data, int data_len, const int *pattern, int pattern_len, int stride, int max_mismatch)
{
    if (data == 0 || pattern == 0 || data_len <= 0 || pattern_len <= 0 || stride <= 0) {
        return -1;
    }

    int limit = data_len - (pattern_len - 1) * stride;
    if (limit <= 0) {
        return -1;
    }

    int best_index = -1;
    int best_mismatch = pattern_len + 1;
    int best_penalty = 2147483647;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < limit; ++i) {
        int mismatches = 0;
        for (int j = 0; j < pattern_len; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(pattern_len - j));
            vint32m1_t vdata = __riscv_vlse32_v_i32m1(data + i + j * stride, byte_stride, vl);
            vint32m1_t vpattern = __riscv_vle32_v_i32m1(pattern + j, vl);
            vbool32_t ne = __riscv_vmsne_vv_i32m1_b32(vdata, vpattern, vl);
            mismatches += (int)__riscv_vcpop_m_b32(ne, vl);
            j += (int)vl;
        }

        int penalty = 0;
        if (mismatches <= best_mismatch) {
            long long penalty64 = 0;
            for (int j = 0; j < pattern_len; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(pattern_len - j));
                vint32m1_t vdata = __riscv_vlse32_v_i32m1(data + i + j * stride, byte_stride, vl);
                vint32m1_t vpattern = __riscv_vle32_v_i32m1(pattern + j, vl);
                vbool32_t ne = __riscv_vmsne_vv_i32m1_b32(vdata, vpattern, vl);

                vint32m1_t diff32 = __riscv_vsub_vv_i32m1(vdata, vpattern, vl);
                vint64m2_t diff64 = __riscv_vsext_vf2_i64m2(diff32, vl);
                vint64m2_t sign64 = __riscv_vsra_vx_i64m2(diff64, 63, vl);
                vint64m2_t abs64 = __riscv_vsub_vv_i64m2(__riscv_vxor_vv_i64m2(diff64, sign64, vl), sign64, vl);

                vint64m2_t z = __riscv_vmv_v_x_i64m2(0, vl);
                vint64m2_t masked_abs = __riscv_vadd_vv_i64m2_m(ne, z, abs64, vl);
                vint64m1_t acc0 = __riscv_vmv_v_x_i64m1(0, vl);
                vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(masked_abs, acc0, vl);
                int64_t chunk = 0;
                __riscv_vse64_v_i64m1(&chunk, red, 1);
                penalty64 += (long long)chunk;
                j += (int)vl;
            }
            penalty = (int)penalty64;
        }

        if (mismatches < best_mismatch || (mismatches == best_mismatch && penalty < best_penalty)) {
            best_mismatch = mismatches;
            best_penalty = penalty;
            best_index = i;
        }

        if (mismatches <= max_mismatch) {
            return i;
        }
    }

    return best_index;
}
