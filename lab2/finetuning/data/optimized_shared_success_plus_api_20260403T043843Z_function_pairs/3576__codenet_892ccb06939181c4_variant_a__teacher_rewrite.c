/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3576
 * Dataset record id: teacher::codenet_892ccb06939181c4_variant_a::grounded_direct_v1
 * sample_id: codenet_892ccb06939181c4_variant_a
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
int build_stride_flags(const int *input, int n, int stride, int *flags) {
    if (input == 0 || flags == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        flags[i] = 0;
    }

    int updates = 0;
    long long reduction = 0;

    for (int base = 2; base < n; ++base) {
        if (flags[base] != 0) {
            continue;
        }

        int pivot_idx = (base * stride) % n;
        int pivot = *(input + pivot_idx);

        for (int mul = base + base; mul < n; mul += base) {
            int idx = (mul * stride) % n;
            int v = *(input + idx);

            if (v <= pivot) {
                if (flags[mul] == 0) {
                    flags[mul] = 1;
                    ++updates;
                }
                reduction += (long long)(pivot - v);
            } else if (v - pivot > base) {
                break;
            }
        }
    }

    for (int k = 1; k < n; ++k) {
        int cur_idx = (k * stride) % n;
        int prev_idx = ((k - 1) * stride) % n;
        int diff = input[cur_idx] - input[prev_idx];

        if (flags[k] == 0) {
            if (diff > 0) {
                reduction += diff;
            }
        } else {
            if (diff < 0) {
                reduction -= diff;
            }
        }
    }

    int folded = (int)(reduction % 1000003LL);
    if (folded < 0) {
        folded += 1000003;
    }
    return updates + folded;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_stride_flags(const int *input, int n, int stride, int *flags)
{
    if (input == 0 || flags == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(flags + i, vzero, vl);
        i += (int)vl;
    }

    int updates = 0;
    long long reduction = 0;

    for (int base = 2; base < n; ++base) {
        if (flags[base] != 0) {
            continue;
        }

        int pivot_idx = (int)(((long long)base * (long long)stride) % (long long)n);
        int pivot = input[pivot_idx];

        for (int mul = base + base; mul < n; mul += base) {
            int idx = (int)(((long long)mul * (long long)stride) % (long long)n);
            int v = input[idx];

            if (v <= pivot) {
                if (flags[mul] == 0) {
                    flags[mul] = 1;
                    ++updates;
                }
                reduction += (long long)(pivot - v);
            } else if (v - pivot > base) {
                break;
            }
        }
    }

    size_t vlmax64 = __riscv_vsetvl_e64m2((size_t)n);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax64);

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int k = 1;
    while (k < n) {
        int remaining = n - k;
        int cur0 = (int)(((long long)k * (long long)stride) % (long long)n);
        int prev0 = (int)(((long long)(k - 1) * (long long)stride) % (long long)n);

        int run_cur = 1 + (n - 1 - cur0) / stride;
        int run_prev = 1 + (n - 1 - prev0) / stride;
        int chunk = remaining;
        if (chunk > run_cur) {
            chunk = run_cur;
        }
        if (chunk > run_prev) {
            chunk = run_prev;
        }

        int done = 0;
        while (done < chunk) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(chunk - done));
            const int *cur_ptr = input + cur0 + done * stride;
            const int *prev_ptr = input + prev0 + done * stride;

            vint32m1_t vcur = __riscv_vlse32_v_i32m1(cur_ptr, byte_stride, vl);
            vint32m1_t vprev = __riscv_vlse32_v_i32m1(prev_ptr, byte_stride, vl);
            vint32m1_t vdiff32 = __riscv_vsub_vv_i32m1(vcur, vprev, vl);
            vint32m1_t vflags = __riscv_vle32_v_i32m1(flags + (k + done), vl);

            vbool32_t m_flag0 = __riscv_vmseq_vx_i32m1_b32(vflags, 0, vl);
            vbool32_t m_flagnz = __riscv_vmsne_vx_i32m1_b32(vflags, 0, vl);
            vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vdiff32, 0, vl);
            vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff32, 0, vl);
            vbool32_t m_add = __riscv_vmand_mm_b32(m_flag0, m_pos, vl);
            vbool32_t m_sub = __riscv_vmand_mm_b32(m_flagnz, m_neg, vl);

            vint64m2_t vdiff64 = __riscv_vwsub_vv_i64m2(vcur, vprev, vl);
            vint64m2_t vadd = __riscv_vmerge_vxm_i64m2(vdiff64, 0, m_add, vl);
            vint64m2_t vneg = __riscv_vneg_v_i64m2(vdiff64, vl);
            vint64m2_t vsub = __riscv_vmerge_vxm_i64m2(vneg, 0, m_sub, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vadd, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vsub, vl);

            done += (int)vl;
        }

        k += chunk;
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax64);
    reduction += __riscv_vmv_x_s_i64m1_i64(vsum);

    int folded = (int)(reduction % 1000003LL);
    if (folded < 0) {
        folded += 1000003;
    }
    return updates + folded;
}
