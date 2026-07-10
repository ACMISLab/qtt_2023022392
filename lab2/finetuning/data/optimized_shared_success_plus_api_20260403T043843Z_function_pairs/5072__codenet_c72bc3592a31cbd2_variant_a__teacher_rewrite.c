/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5072
 * Dataset record id: teacher::codenet_c72bc3592a31cbd2_variant_a::grounded_direct_v1
 * sample_id: codenet_c72bc3592a31cbd2_variant_a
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
int build_masked_stride_profile(const char *word, char *hidden, int max_len,
                                int *lanes, int lane_count, int stride) {
    if (word == 0 || hidden == 0 || lanes == 0 || max_len <= 0 || lane_count <= 0 || stride <= 0) {
        return -1;
    }

    for (int i = 0; i < lane_count; ++i) {
        lanes[i] = 0;
    }

    int len = 0;
    for (; len < max_len - 1; ++len) {
        unsigned char c = (unsigned char)word[len];
        if (c == '\0') {
            break;
        }

        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) {
            *(hidden + len) = '_';
        } else {
            *(hidden + len) = (char)c;
        }

        int lane = (len * stride) % lane_count;
        if (c >= '0' && c <= '9') {
            lanes[lane] += (int)(c - '0') * 3;
        } else if ((c & 1u) == 0u) {
            lanes[lane] += (int)c;
        } else {
            lanes[lane] -= (int)c;
        }

        if (len >= stride) {
            int prev_lane = (len - stride) % lane_count;
            if (lanes[prev_lane] > lanes[lane]) {
                lanes[lane] += lanes[prev_lane] / 5;
            }
        }
    }

    hidden[len] = '\0';

    int reduced = 0;
    for (int i = 0; i < lane_count; ++i) {
        if (lanes[i] < 0) {
            lanes[i] = -lanes[i];
        }
        reduced += lanes[i] * (i + 1);
    }

    return reduced + len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_masked_stride_profile(const char *word, char *hidden, int max_len, int *lanes, int lane_count, int stride)
{
    if (word == 0 || hidden == 0 || lanes == 0 || max_len <= 0 || lane_count <= 0 || stride <= 0) {
        return -1;
    }

    for (int i = 0; i < lane_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(lane_count - i));
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(lanes + i), zeros, vl);
        i += (int)vl;
    }

    int len = 0;
    for (; len < max_len - 1; ++len) {
        unsigned char c = (unsigned char)word[len];
        if (c == '\0') {
            break;
        }

        if ((c >= (unsigned char)'a' && c <= (unsigned char)'z') ||
            (c >= (unsigned char)'A' && c <= (unsigned char)'Z')) {
            hidden[len] = '_';
        } else {
            hidden[len] = (char)c;
        }

        int lane = (len * stride) % lane_count;
        if (c >= (unsigned char)'0' && c <= (unsigned char)'9') {
            lanes[lane] += (int)(c - (unsigned char)'0') * 3;
        } else if ((c & 1u) == 0u) {
            lanes[lane] += (int)c;
        } else {
            lanes[lane] -= (int)c;
        }

        if (len >= stride) {
            int prev_lane = (len - stride) % lane_count;
            if (lanes[prev_lane] > lanes[lane]) {
                lanes[lane] += lanes[prev_lane] / 5;
            }
        }
    }

    hidden[len] = '\0';

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)lane_count);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < lane_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(lane_count - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(lanes + i), vl);

        vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
        vint32m1_t vabs = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(v, sign, vl), sign, vl);
        __riscv_vse32_v_i32m1((int32_t *)(lanes + i), vabs, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t w_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)(i + 1), vl);
        vint32m1_t w = __riscv_vreinterpret_v_u32m1_i32m1(w_u);

        vacc = __riscv_vadd_vv_i64m2(vacc, __riscv_vwmul_vv_i64m2(vabs, w, vl), vl);
        i += (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    int64_t reduced64;
    __riscv_vse64_v_i64m1(&reduced64, vred, 1);

    return (int)reduced64 + len;
}
