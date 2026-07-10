/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4747
 * Dataset record id: teacher::codenet_b8d4897c42e804a9_variant_a::grounded_direct_v1
 * sample_id: codenet_b8d4897c42e804a9_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int topo_order_stride_reduce(
    int n,
    const int *row_ptr,
    const int *col_idx,
    int *in_deg,
    int *queue_buf,
    int *order_out,
    int step,
    long long *score_out)
{
    int head = 0;
    int tail = 0;
    int produced = 0;
    long long score = 0;

    if (n < 0 || row_ptr == 0 || col_idx == 0 || in_deg == 0 || queue_buf == 0 || order_out == 0) {
        if (score_out != 0) {
            *score_out = 0;
        }
        return 0;
    }

    if (step <= 0) {
        step = 1;
    }

    for (int i = 0; i < n; ++i) {
        if (in_deg[i] == 0) {
            queue_buf[tail++] = i;
        }
    }

    while (head < tail) {
        int v = queue_buf[head++];
        order_out[produced++] = v;

        for (int e = row_ptr[v]; e < row_ptr[v + 1]; ++e) {
            int to = col_idx[e];
            int next = in_deg[to] - 1;
            in_deg[to] = next;
            if (next == 0) {
                queue_buf[tail++] = to;
            }
        }
    }

    if (produced != n) {
        if (score_out != 0) {
            *score_out = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; i += step) {
        int v = order_out[i];
        if ((i / step) & 1) {
            score -= (long long)(v + 1) * (i + 1);
        } else {
            score += (long long)(v + 1) * (i + 1);
        }
    }

    if (score_out != 0) {
        *score_out = score;
    }
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int topo_order_stride_reduce(
    int n,
    const int *row_ptr,
    const int *col_idx,
    int *in_deg,
    int *queue_buf,
    int *order_out,
    int step,
    long long *score_out)
{
    int head = 0;
    int tail = 0;
    int produced = 0;

    if (n < 0 || row_ptr == 0 || col_idx == 0 || in_deg == 0 || queue_buf == 0 || order_out == 0) {
        if (score_out != 0) {
            *score_out = 0;
        }
        return 0;
    }

    if (step <= 0) {
        step = 1;
    }

    for (int i = 0; i < n; ++i) {
        if (in_deg[i] == 0) {
            queue_buf[tail++] = i;
        }
    }

    while (head < tail) {
        int v = queue_buf[head++];
        order_out[produced++] = v;

        for (int e = row_ptr[v]; e < row_ptr[v + 1]; ++e) {
            int to = col_idx[e];
            int next = in_deg[to] - 1;
            in_deg[to] = next;
            if (next == 0) {
                queue_buf[tail++] = to;
            }
        }
    }

    if (produced != n) {
        if (score_out != 0) {
            *score_out = 0;
        }
        return 0;
    }

    long long score = 0;
    if (n > 0) {
        const int sample_count = (n - 1) / step + 1;
        const ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)sample_count);
        const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

        for (int k0 = 0; k0 < sample_count; k0 += (int)vlmax) {
            const size_t remaining = (size_t)sample_count - (size_t)k0;
            const vbool32_t mvalid = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

            const vuint32m1_t vk = __riscv_vadd_vx_u32m1(vid, (uint32_t)k0, vlmax);

            const vuint32m1_t vi_u32 = __riscv_vmul_vx_u32m1(vk, (uint32_t)step, vlmax);
            const vuint32m1_t vi1_u32 = __riscv_vadd_vx_u32m1(vi_u32, 1u, vlmax);
            const vint32m1_t vi1_i32 = __riscv_vreinterpret_v_u32m1_i32m1(vi1_u32);
            const vint64m2_t vi1_64 = __riscv_vsext_vf2_i64m2(vi1_i32, vlmax);

            const int32_t *base_ptr = (const int32_t *)(order_out + (ptrdiff_t)k0 * (ptrdiff_t)step);
            const vint32m1_t vord = __riscv_vlse32_v_i32m1_m(mvalid, base_ptr, byte_stride, vlmax);
            const vint32m1_t vord1 = __riscv_vadd_vx_i32m1(vord, 1, vlmax);
            const vint64m2_t vord1_64 = __riscv_vsext_vf2_i64m2(vord1, vlmax);

            const vint64m2_t term = __riscv_vmul_vv_i64m2(vord1_64, vi1_64, vlmax);

            const vuint32m1_t vpar = __riscv_vand_vx_u32m1(vk, 1u, vlmax);
            const vuint32m1_t vpar2 = __riscv_vsll_vx_u32m1(vpar, 1, vlmax);
            const vuint32m1_t vsign_u = __riscv_vrsub_vx_u32m1(vpar2, 1u, vlmax);
            const vint32m1_t vsign_i32 = __riscv_vreinterpret_v_u32m1_i32m1(vsign_u);
            const vint64m2_t vsign_64 = __riscv_vsext_vf2_i64m2(vsign_i32, vlmax);

            const vint64m2_t term_signed = __riscv_vmul_vv_i64m2(term, vsign_64, vlmax);
            vsum = __riscv_vadd_vv_i64m2_m(mvalid, vsum, term_signed, vlmax);
        }

        score = (long long)__riscv_vmv_x_s_i64m1_i64(
            __riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, 1), vlmax));
    }

    if (score_out != 0) {
        *score_out = score;
    }
    return 1;
}
