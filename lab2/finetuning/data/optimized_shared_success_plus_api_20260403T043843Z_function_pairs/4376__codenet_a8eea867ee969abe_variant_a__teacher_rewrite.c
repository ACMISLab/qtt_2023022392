/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4376
 * Dataset record id: teacher::codenet_a8eea867ee969abe_variant_a::grounded_direct_v1
 * sample_id: codenet_a8eea867ee969abe_variant_a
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
int stride_conditional_pack(const int *arr, int arr_size, int stride, int limit, int *packed, long long *packed_sum)
{
    if (!arr || !packed || !packed_sum || arr_size <= 0) {
        if (packed_sum) {
            *packed_sum = 0;
        }
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int write = 0;
    long long sum = 0;
    int prev = 0;

    for (int i = 0; i < arr_size; i += stride) {
        int v = arr[i];
        if (v <= limit) {
            packed[write] = v;
            sum += v;
            write++;
        } else {
            int delta = v - prev;
            if (delta < 0) {
                delta = -delta;
            }
            if (delta <= limit) {
                packed[write] = delta;
                sum += delta;
                write++;
            }
        }
        prev = v;
    }

    for (int i = 1; i < write; ++i) {
        if (packed[i] < packed[i - 1]) {
            packed[i] = packed[i - 1];
        }
    }

    *packed_sum = sum;
    return write;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditional_pack(const int *arr, int arr_size, int stride, int limit, int *packed, long long *packed_sum)
{
    if (!arr || !packed || !packed_sum || arr_size <= 0) {
        if (packed_sum) {
            *packed_sum = 0;
        }
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int write = 0;
    long long sum = 0;
    int prev = 0;

    for (int i = 0; i < arr_size; i += stride) {
        int v = arr[i];
        if (v <= limit) {
            packed[write++] = v;
            sum += v;
        } else {
            int delta = v - prev;
            if (delta < 0) {
                delta = -delta;
            }
            if (delta <= limit) {
                packed[write++] = delta;
                sum += delta;
            }
        }
        prev = v;
    }

    if (write > 1) {
        int prev_out = packed[0];
        for (int j = 1; j < write; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(write - j));
            vint32m1_t vcur = __riscv_vle32_v_i32m1(packed + j, vl);

            const int min_int = (-2147483647 - 1);
            vint32m1_t vfill = __riscv_vmv_v_x_i32m1(min_int, vl);
            vint32m1_t vprev0 = __riscv_vslide1up_vx_i32m1(vfill, prev_out, vl);
            vcur = __riscv_vmax_vv_i32m1(vcur, vprev0, vl);

            for (size_t off = 1; off < vl; off <<= 1) {
                vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vfill, vcur, off, vl);
                vcur = __riscv_vmax_vv_i32m1(vcur, vshift, vl);
            }

            __riscv_vse32_v_i32m1(packed + j, vcur, vl);

            vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vcur, vl - 1, vl);
            prev_out = __riscv_vmv_x_s_i32m1_i32(vlast);
            j += (int)vl;
        }
    }

    *packed_sum = sum;
    return write;
}
