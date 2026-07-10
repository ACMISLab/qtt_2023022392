/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0831
 * Dataset record id: teacher::codenet_1302c63b70bdf487_variant_a::grounded_direct_v1
 * sample_id: codenet_1302c63b70bdf487_variant_a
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
int grouped_stride_filter_reduce(const int *values, int n, int base_stride,
                                 unsigned char *vis, int *bucket, int bucket_count)
{
    if (values == 0 || vis == 0 || bucket == 0 || n <= 0 || bucket_count <= 0) {
        return 0;
    }
    if (base_stride < 1) {
        base_stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        vis[i] = 0;
    }
    for (int b = 0; b < bucket_count; ++b) {
        bucket[b] = 0;
    }

    int total = 0;

    for (int i = 0; i < n; ++i) {
        if (vis[i] != 0) {
            continue;
        }

        int group = i % bucket_count;
        int stride = base_stride + (group & 1);
        int pivot = values[i];

        for (int j = i; j < n; j += stride) {
            int cur = *(values + j);
            if (cur >= pivot) {
                bucket[group] += cur;
                vis[j] = 1;
            } else if (j > i) {
                bucket[group] -= (pivot - cur);
                if (vis[j] == 0) {
                    vis[j] = 2;
                }
            }
        }

        if ((bucket[group] & 1) == 0) {
            total += bucket[group];
        } else {
            total -= bucket[group];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int grouped_stride_filter_reduce(const int *values, int n, int base_stride, unsigned char *vis, int *bucket, int bucket_count)
{
    if (values == 0 || vis == 0 || bucket == 0 || n <= 0 || bucket_count <= 0) {
        return 0;
    }
    if (base_stride < 1) {
        base_stride = 1;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(n - i));
        vuint8m8_t vz = __riscv_vmv_v_x_u8m8(0, vl);
        __riscv_vse8_v_u8m8((uint8_t *)vis + i, vz, vl);
        i += (int)vl;
    }
    for (int b = 0; b < bucket_count; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(bucket_count - b));
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8((int32_t *)bucket + b, vz, vl);
        b += (int)vl;
    }

    int total = 0;

    for (int i = 0; i < n; ++i) {
        if (vis[i] != 0) {
            continue;
        }

        int group = i % bucket_count;
        int stride = base_stride + (group & 1);
        int pivot = values[i];

        int bg = bucket[group];
        bg += pivot;
        vis[i] = 1;

        int j0 = i + stride;
        if (j0 < n) {
            int count = ((n - 1 - j0) / stride) + 1;

            const size_t vlmax = __riscv_vsetvl_e32m4((size_t)count);
            const vuint32m4_t vid = __riscv_vid_v_u32m4(vlmax);
            vint32m4_t vsum = __riscv_vmv_v_x_i32m4(0, vlmax);
            vint32m4_t vcnt_lt = __riscv_vmv_v_x_i32m4(0, vlmax);
            const vint32m4_t vzero32 = __riscv_vmv_v_x_i32m4(0, vlmax);

            const ptrdiff_t vstride_bytes =
                (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
            const ptrdiff_t vis_stride_bytes = (ptrdiff_t)stride;

            const int32_t *pval = (const int32_t *)(values + j0);
            uint8_t *pvis = (uint8_t *)vis + j0;

            int pos = 0;
            while (pos < count) {
                int rem = count - pos;
                size_t chunk = (rem < (int)vlmax) ? (size_t)rem : vlmax;

                vint32m4_t vcur;
                vbool8_t tmask;
                if (rem >= (int)vlmax) {
                    vcur = __riscv_vlse32_v_i32m4(pval, vstride_bytes, vlmax);
                } else {
                    tmask = __riscv_vmsltu_vx_u32m4_b8(vid, (uint32_t)rem, vlmax);
                    vcur = __riscv_vlse32_v_i32m4_m(tmask, pval, vstride_bytes, vlmax);
                    vcur = __riscv_vmerge_vxm_i32m4(vcur, 0, __riscv_vmnot_m_b8(tmask, vlmax), vlmax);
                }

                vsum = __riscv_vadd_vv_i32m4(vsum, vcur, vlmax);

                vbool8_t mlt = __riscv_vmslt_vx_i32m4_b8(vcur, pivot, vlmax);
                if (rem < (int)vlmax) {
                    mlt = __riscv_vmand_mm_b8(mlt, tmask, vlmax);
                }
                vint32m4_t vlt1 = __riscv_vmerge_vxm_i32m4(vzero32, 1, mlt, vlmax);
                vcnt_lt = __riscv_vadd_vv_i32m4(vcnt_lt, vlt1, vlmax);

                vuint8m1_t vvis_old = __riscv_vlse8_v_u8m1(pvis, vis_stride_bytes, chunk);
                vuint8m1_t vvis_new = vvis_old;

                vbool8_t mge = __riscv_vmnot_m_b8(mlt, chunk);
                vvis_new = __riscv_vmerge_vxm_u8m1(vvis_new, 1, mge, chunk);

                vbool8_t mvis0 = __riscv_vmseq_vx_u8m1_b8(vvis_old, 0, chunk);
                vbool8_t mset2 = __riscv_vmand_mm_b8(mlt, mvis0, chunk);
                vvis_new = __riscv_vmerge_vxm_u8m1(vvis_new, 2, mset2, chunk);
                __riscv_vsse8_v_u8m1(pvis, vis_stride_bytes, vvis_new, chunk);

                pval += (ptrdiff_t)chunk * (ptrdiff_t)stride;
                pvis += (ptrdiff_t)chunk * (ptrdiff_t)stride;
                pos += (int)chunk;
            }

            vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, 1);
            vint32m1_t vs = __riscv_vredsum_vs_i32m4_i32m1(vsum, vzero1, vlmax);
            vint32m1_t vc = __riscv_vredsum_vs_i32m4_i32m1(vcnt_lt, vzero1, vlmax);
            int32_t sum_s = 0;
            int32_t cnt_s = 0;
            __riscv_vse32_v_i32m1(&sum_s, vs, 1);
            __riscv_vse32_v_i32m1(&cnt_s, vc, 1);

            bg += (int)(sum_s - (int32_t)pivot * cnt_s);
        }

        bucket[group] = bg;

        if ((bg & 1) == 0) {
            total += bg;
        } else {
            total -= bg;
        }
    }

    return total;
}
