/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4150
 * Dataset record id: teacher::codenet_9f9aa38f44ca8dfc_variant_a::grounded_direct_v1
 * sample_id: codenet_9f9aa38f44ca8dfc_variant_a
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
int reduce_grouped_stride(const int *src, int n, int stride,
                         int open_tag, int close_tag,
                         int *stack, int stack_cap,
                         int *dst, int dst_cap)
{
    int i = 0;
    int top = 0;
    int out_n = 0;

    if (!src || !stack || !dst || n < 0 || stride <= 0 || stack_cap <= 0 || dst_cap <= 0) {
        return -10;
    }

    while (i < n) {
        int v = src[i];

        if (v == open_tag) {
            if (top >= stack_cap) {
                return -1;
            }
            stack[top] = open_tag;
            top++;
        } else if (v == close_tag) {
            int seg_sum = 0;
            int found_open = 0;

            while (top > 0) {
                int t = stack[top - 1];
                top--;
                if (t == open_tag) {
                    found_open = 1;
                    break;
                }
                seg_sum += t;
            }

            if (!found_open) {
                return -2;
            }

            if (top > 0 && stack[top - 1] != open_tag) {
                stack[top - 1] += seg_sum;
            } else {
                if (out_n >= dst_cap) {
                    return -3;
                }
                dst[out_n] = seg_sum;
                out_n++;
            }
        } else {
            if (top > 0 && stack[top - 1] != open_tag) {
                stack[top - 1] += v;
            } else {
                if (top >= stack_cap) {
                    return -1;
                }
                stack[top] = v;
                top++;
            }
        }

        i += stride;
    }

    while (top > 0) {
        if (stack[top - 1] == open_tag) {
            return -4;
        }
        if (out_n >= dst_cap) {
            return -3;
        }
        dst[out_n] = stack[top - 1];
        out_n++;
        top--;
    }

    i = 0;
    while (i < out_n / 2) {
        int tmp = dst[i];
        dst[i] = dst[out_n - 1 - i];
        dst[out_n - 1 - i] = tmp;
        i++;
    }

    return out_n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_grouped_stride(const int *src, int n, int stride, int open_tag, int close_tag, int *stack, int stack_cap, int *dst, int dst_cap)
{
    int i = 0;
    int top = 0;
    int out_n = 0;

    if (!src || !stack || !dst || n < 0 || stride <= 0 || stack_cap <= 0 || dst_cap <= 0) {
        return -10;
    }

    while (i < n) {
        int v = src[i];

        if (v == open_tag) {
            if (top >= stack_cap) {
                return -1;
            }
            stack[top] = open_tag;
            top++;
        } else if (v == close_tag) {
            int seg_sum = 0;
            int found_open = 0;

            while (top > 0) {
                int t = stack[top - 1];
                top--;
                if (t == open_tag) {
                    found_open = 1;
                    break;
                }
                seg_sum += t;
            }

            if (!found_open) {
                return -2;
            }

            if (top > 0 && stack[top - 1] != open_tag) {
                stack[top - 1] += seg_sum;
            } else {
                if (out_n >= dst_cap) {
                    return -3;
                }
                dst[out_n] = seg_sum;
                out_n++;
            }
        } else {
            if (top > 0 && stack[top - 1] != open_tag) {
                stack[top - 1] += v;
            } else {
                if (top >= stack_cap) {
                    return -1;
                }
                stack[top] = v;
                top++;
            }
        }

        i += stride;
    }

    while (top > 0) {
        if (stack[top - 1] == open_tag) {
            return -4;
        }
        if (out_n >= dst_cap) {
            return -3;
        }
        dst[out_n] = stack[top - 1];
        out_n++;
        top--;
    }

    int half = out_n / 2;
    int k = 0;
    while (k < half) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(half - k));
        int right_start = out_n - k - (int)vl;

        vint32m1_t vleft = __riscv_vle32_v_i32m1(dst + k, vl);
        vint32m1_t vright = __riscv_vle32_v_i32m1(dst + right_start, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t ridx = __riscv_vrsub_vx_u32m1(vid, (uint32_t)(vl - 1U), vl);

        vint32m1_t vleft_r = __riscv_vrgather_vv_i32m1(vleft, ridx, vl);
        vint32m1_t vright_r = __riscv_vrgather_vv_i32m1(vright, ridx, vl);

        __riscv_vse32_v_i32m1(dst + k, vright_r, vl);
        __riscv_vse32_v_i32m1(dst + right_start, vleft_r, vl);
        k += (int)vl;
    }

    return out_n;
}
