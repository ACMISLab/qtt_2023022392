/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0344
 * Dataset record id: teacher::codenet_043c989e06da8cc8_variant_a::grounded_direct_v1
 * sample_id: codenet_043c989e06da8cc8_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int stride_filter_insert_reduce(const int *src, int n, int stride, int threshold, int *sorted_buf, int buf_len) {
    if (src == 0 || sorted_buf == 0 || n <= 0 || stride <= 0 || buf_len <= 0) {
        return 0;
    }

    int used = 0;
    int sum = 0;
    int idx = 0;

    while (idx < n) {
        int v = *(src + idx);
        if (v >= threshold) {
            sum += v;

            if (used < buf_len) {
                int j = used - 1;
                while (j >= 0 && v < sorted_buf[j]) {
                    sorted_buf[j + 1] = sorted_buf[j];
                    j--;
                }
                sorted_buf[j + 1] = v;
                used++;
            } else if (v < sorted_buf[used - 1]) {
                int j = used - 2;
                while (j >= 0 && v < sorted_buf[j]) {
                    sorted_buf[j + 1] = sorted_buf[j];
                    j--;
                }
                sorted_buf[j + 1] = v;
            }
        }
        idx += stride;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_filter_insert_reduce(const int *src, int n, int stride, int threshold, int *sorted_buf, int buf_len)
{
    if (src == 0 || sorted_buf == 0 || n <= 0 || stride <= 0 || buf_len <= 0) {
        return 0;
    }

    int used = 0;
    int sum = 0;
    int count = ((n - 1) / stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        const int *base = src + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t mthr = __riscv_vmsge_vx_i32m1_b32(vs, threshold, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vkeep = __riscv_vmerge_vvm_i32m1(vzero, vs, mthr, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vkeep, vzero, vl);
        sum += (int)__riscv_vmv_x_s_i32m1_i32(vred);

        if (__riscv_vcpop_m_b32(mthr, vl) != 0) {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vbool32_t m = mthr;
            for (;;) {
                long idx = __riscv_vfirst_m_b32(m, vl);
                if (idx < 0) {
                    break;
                }

                int v = base[(ptrdiff_t)idx * (ptrdiff_t)stride];
                if (used < buf_len) {
                    int j = used - 1;
                    while (j >= 0 && v < sorted_buf[j]) {
                        sorted_buf[j + 1] = sorted_buf[j];
                        --j;
                    }
                    sorted_buf[j + 1] = v;
                    ++used;
                } else if (v < sorted_buf[used - 1]) {
                    int j = used - 2;
                    while (j >= 0 && v < sorted_buf[j]) {
                        sorted_buf[j + 1] = sorted_buf[j];
                        --j;
                    }
                    sorted_buf[j + 1] = v;
                }

                vbool32_t midx = __riscv_vmseq_vx_u32m1_b32(vid, (uint32_t)idx, vl);
                m = __riscv_vmandn_mm_b32(m, midx, vl);
            }
        }

        i += (int)vl;
    }

    return sum;
}
