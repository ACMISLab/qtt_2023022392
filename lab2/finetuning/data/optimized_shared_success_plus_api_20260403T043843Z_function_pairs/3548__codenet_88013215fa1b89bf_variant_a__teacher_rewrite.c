/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3548
 * Dataset record id: teacher::codenet_88013215fa1b89bf_variant_a::grounded_direct_v1
 * sample_id: codenet_88013215fa1b89bf_variant_a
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
int selective_stride_reduce(const int *data, int n, int stride, int cutoff, int *active)
{
    if (data == 0 || active == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        active[i] = 1;
    }
    if (n > 0) {
        active[0] = 0;
    }
    if (n > 1) {
        active[1] = 0;
    }

    for (int base = 2; (long long)base * (long long)base < n; ++base) {
        if (active[base]) {
            for (int idx = base + base; idx < n; idx += base) {
                if (data[idx] <= cutoff) {
                    active[idx] = 0;
                } else if (((idx - base) % (base + 1) == 0) && data[idx] < data[base]) {
                    active[idx] = 0;
                }
            }
        }
    }

    int acc = 0;
    for (int i = 0; i < n; i += stride) {
        if (active[i]) {
            acc += data[i];
        } else if (data[i] > cutoff) {
            acc -= data[i] / ((i % 5) + 1);
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int selective_stride_reduce(const int *data, int n, int stride, int cutoff, int *active)
{
    if (data == 0 || active == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(active + i), ones, vl);
        i += (int)vl;
    }
    if (n > 0) {
        active[0] = 0;
    }
    if (n > 1) {
        active[1] = 0;
    }

    for (int base = 2; (long long)base * (long long)base < n; ++base) {
        if (active[base]) {
            const int data_base = data[base];
            const int mod = base + 1;
            for (int idx = base + base; idx < n; idx += base) {
                const int v = data[idx];
                if (v <= cutoff) {
                    active[idx] = 0;
                } else if (((idx - base) % mod == 0) && v < data_base) {
                    active[idx] = 0;
                }
            }
        }
    }

    int acc = 0;

    const int count = ((n - 1) / stride) + 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);

    if ((int)vlmax > 0 && count >= (int)vlmax) {
        const int full = count - (count % (int)vlmax);

        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int t = 0; t < full; t += (int)vlmax) {
            const int32_t *dptr = (const int32_t *)(data + (ptrdiff_t)t * (ptrdiff_t)stride);
            const int32_t *aptr = (const int32_t *)(active + (ptrdiff_t)t * (ptrdiff_t)stride);

            const vint32m1_t vdata = __riscv_vlse32_v_i32m1(dptr, byte_stride, vlmax);
            const vint32m1_t vact = __riscv_vlse32_v_i32m1(aptr, byte_stride, vlmax);

            const vbool32_t m_active = __riscv_vmsne_vx_i32m1_b32(vact, 0, vlmax);
            vacc = __riscv_vadd_vv_i32m1_m(m_active, vacc, vdata, vlmax);

            const vbool32_t m_inactive = __riscv_vmseq_vx_i32m1_b32(vact, 0, vlmax);
            const vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vdata, cutoff, vlmax);
            const vbool32_t m_sub = __riscv_vmand_mm_b32(m_inactive, m_gt, vlmax);

            const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
            const vuint32m1_t voff = __riscv_vmul_vx_u32m1(vid, (uint32_t)stride, vlmax);
            const uint32_t start_i = (uint32_t)((uint64_t)(uint32_t)t * (uint64_t)(uint32_t)stride);
            const vuint32m1_t vidx = __riscv_vadd_vx_u32m1(voff, start_i, vlmax);
            const vuint32m1_t vrem = __riscv_vremu_vx_u32m1(vidx, 5u, vlmax);
            const vuint32m1_t vden_u = __riscv_vadd_vx_u32m1(vrem, 1u, vlmax);
            const vint32m1_t vden = __riscv_vreinterpret_v_u32m1_i32m1(vden_u);

            const vint32m1_t vq = __riscv_vdiv_vv_i32m1(vdata, vden, vlmax);
            vacc = __riscv_vsub_vv_i32m1_m(m_sub, vacc, vq, vlmax);
        }

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        acc += (int)__riscv_vmv_x_s_i32m1_i32(vred);

        for (int i = full * stride; i < n; i += stride) {
            const int v = data[i];
            if (active[i]) {
                acc += v;
            } else if (v > cutoff) {
                acc -= v / ((i % 5) + 1);
            }
        }
    } else {
        for (int i = 0; i < n; i += stride) {
            const int v = data[i];
            if (active[i]) {
                acc += v;
            } else if (v > cutoff) {
                acc -= v / ((i % 5) + 1);
            }
        }
    }

    return acc;
}
