/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2911
 * Dataset record id: teacher::codenet_6b7edf627e525b68_variant_b::grounded_direct_v1
 * sample_id: codenet_6b7edf627e525b68_variant_b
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
int build_blocked_two_hop_scores(const int *edges, int *scores, int vertex_count, int stride, int block_size)
{
    int i, j, k, kb, kend;
    if (edges == 0 || scores == 0 || vertex_count <= 0 || stride < vertex_count) {
        return -1;
    }

    if (block_size <= 0) {
        block_size = 16;
    }

    for (i = 0; i < vertex_count; ++i) {
        int *score_row = scores + i * stride;
        for (j = 0; j < vertex_count; ++j) {
            score_row[j] = 0;
        }
    }

    for (i = 0; i < vertex_count; ++i) {
        const int *src_row = edges + i * stride;
        int *dst_row = scores + i * stride;

        for (kb = 0; kb < vertex_count; kb += block_size) {
            kend = kb + block_size;
            if (kend > vertex_count) {
                kend = vertex_count;
            }

            for (k = kb; k < kend; ++k) {
                int w_ik = src_row[k];
                const int *mid_row;

                if (w_ik == 0) {
                    continue;
                }

                mid_row = edges + k * stride;
                for (j = 0; j < vertex_count; ++j) {
                    dst_row[j] += w_ik * mid_row[j];
                }
            }
        }

        if (dst_row[i] > 0) {
            dst_row[i] = 0;
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_blocked_two_hop_scores(const int *edges, int *scores, int vertex_count, int stride, int block_size)
{
    int i, j, k, kb, kend;
    if (edges == 0 || scores == 0 || vertex_count <= 0 || stride < vertex_count) {
        return -1;
    }

    if (block_size <= 0) {
        block_size = 16;
    }

    for (i = 0; i < vertex_count; ++i) {
        int *score_row = scores + i * stride;
        for (j = 0; j < vertex_count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(vertex_count - j));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(score_row + j, vzero, vl);
            j += (int)vl;
        }
    }

    for (i = 0; i < vertex_count; ++i) {
        const int *src_row = edges + i * stride;
        int *dst_row = scores + i * stride;

        for (kb = 0; kb < vertex_count; kb += block_size) {
            kend = kb + block_size;
            if (kend > vertex_count) {
                kend = vertex_count;
            }

            for (k = kb; k < kend; ++k) {
                int w_ik = src_row[k];
                const int *mid_row;

                if (w_ik == 0) {
                    continue;
                }

                mid_row = edges + k * stride;
                for (j = 0; j < vertex_count; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(vertex_count - j));
                    vint32m1_t vmid = __riscv_vle32_v_i32m1(mid_row + j, vl);
                    vint32m1_t vprod = __riscv_vmul_vx_i32m1(vmid, w_ik, vl);
                    vint32m1_t vdst = __riscv_vle32_v_i32m1(dst_row + j, vl);
                    vdst = __riscv_vadd_vv_i32m1(vdst, vprod, vl);
                    __riscv_vse32_v_i32m1(dst_row + j, vdst, vl);
                    j += (int)vl;
                }
            }
        }

        if (dst_row[i] > 0) {
            dst_row[i] = 0;
        }
    }

    return 0;
}
