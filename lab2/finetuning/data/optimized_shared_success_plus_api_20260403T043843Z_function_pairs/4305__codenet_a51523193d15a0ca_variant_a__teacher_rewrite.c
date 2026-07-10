/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4305
 * Dataset record id: teacher::codenet_a51523193d15a0ca_variant_a::grounded_direct_v1
 * sample_id: codenet_a51523193d15a0ca_variant_a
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
int count_strided_quad_windows(const int *data, int n, int stride, int target, int *offset_hits, int offset_cap) {
    int total_hits = 0;
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int off = 0; off < stride && off < n; ++off) {
        int local_hits = 0;
        int best_error = -1;

        for (int i = off; i + 3 * stride < n; i += stride) {
            int sum = *(data + i)
                    + *(data + i + stride)
                    + *(data + i + 2 * stride)
                    + *(data + i + 3 * stride);

            if (sum == target) {
                local_hits++;
            } else {
                int err = sum - target;
                if (err < 0) {
                    err = -err;
                }
                if (best_error < 0 || err < best_error) {
                    best_error = err;
                }
            }
        }

        if (offset_hits != 0 && off < offset_cap) {
            if (local_hits > 0) {
                offset_hits[off] = local_hits;
            } else {
                offset_hits[off] = (best_error < 0) ? 0 : -best_error;
            }
        }

        total_hits += local_hits;
    }

    return total_hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quad_windows(const int *data, int n, int stride, int target, int *offset_hits, int offset_cap)
{
    int total_hits = 0;
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)~0ULL);
    const vint32m1_t vint_max = __riscv_vmv_v_x_i32m1(0x7fffffff, vlmax);
    const vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int off = 0; off < stride && off < n; ++off) {
        long long last_start = (long long)n - 1LL - 3LL * (long long)stride;
        int count = 0;
        if ((long long)off <= last_start) {
            count = (int)(((last_start - (long long)off) / (long long)stride) + 1LL);
        }

        int local_hits = 0;
        int best_error = -1;
        if (count == 0) {
            if (offset_hits != 0 && off < offset_cap) {
                offset_hits[off] = 0;
            }
            continue;
        }

        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        vuint32m1_t vhit_acc = vzero_u32;
        vint32m1_t verr_min = vint_max;
        for (int k = 0; k < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
            const int *base = data + off + k * stride;

            vint32m1_t v0 = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
            vint32m1_t v1 = __riscv_vlse32_v_i32m1(base + stride, byte_stride, vl);
            vint32m1_t v2 = __riscv_vlse32_v_i32m1(base + 2 * stride, byte_stride, vl);
            vint32m1_t v3 = __riscv_vlse32_v_i32m1(base + 3 * stride, byte_stride, vl);

            vint32m1_t v01 = __riscv_vadd_vv_i32m1(v0, v1, vl);
            vint32m1_t v23 = __riscv_vadd_vv_i32m1(v2, v3, vl);
            vint32m1_t vsum = __riscv_vadd_vv_i32m1(v01, v23, vl);

            vbool32_t m_hit = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
            vhit_acc = __riscv_vadd_vx_u32m1_m(m_hit, vhit_acc, 1u, vl);

            vbool32_t m_nonhit = __riscv_vmnot_m_b32(m_hit, vl);
            vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vsum, target, vl);
            vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
            vuint32m1_t udiff = __riscv_vreinterpret_v_i32m1_u32m1(vdiff);
            vuint32m1_t udiff_neg = __riscv_vrsub_vx_u32m1(udiff, 0, vl);
            vuint32m1_t uabs = __riscv_vmerge_vvm_u32m1(udiff, udiff_neg, m_neg, vl);
            vint32m1_t verr = __riscv_vreinterpret_v_u32m1_i32m1(uabs);
            verr_min = __riscv_vmin_vv_i32m1_m(m_nonhit, verr_min, verr, vl);

            k += (int)vl;
        }

        __riscv_vsetvl_e32m1(vlmax);
        vuint32m1_t vhit_sum = __riscv_vredsum_vs_u32m1_u32m1(vhit_acc, vzero_u32, vlmax);
        local_hits = (int)__riscv_vmv_x_s_u32m1_u32(vhit_sum);

        vint32m1_t vmin_vec = __riscv_vredmin_vs_i32m1_i32m1(verr_min, vint_max, vlmax);
        int min_err = __riscv_vmv_x_s_i32m1_i32(vmin_vec);
        if (min_err != 0x7fffffff) {
            best_error = min_err;
        }

        if (offset_hits != 0 && off < offset_cap) {
            if (local_hits > 0) {
                offset_hits[off] = local_hits;
            } else {
                offset_hits[off] = (best_error < 0) ? 0 : -best_error;
            }
        }

        total_hits += local_hits;
    }

    return total_hits;
}
