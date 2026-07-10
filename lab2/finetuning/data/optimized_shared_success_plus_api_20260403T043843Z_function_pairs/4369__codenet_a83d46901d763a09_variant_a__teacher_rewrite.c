/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4369
 * Dataset record id: teacher::codenet_a83d46901d763a09_variant_a::grounded_direct_v1
 * sample_id: codenet_a83d46901d763a09_variant_a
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
int stride_conditional_reduce(const int *src, int n, int max_step, int *flag) {
    if (n <= 0) {
        return 0;
    }
    if (max_step < 2) {
        max_step = 2;
    }
    if (max_step > n - 1) {
        max_step = n - 1;
    }

    for (int i = 0; i < n; ++i) {
        flag[i] = 0;
    }

    for (int step = 2; step <= max_step; ++step) {
        int offset = src[step - 1] % step;
        if (offset < 0) {
            offset += step;
        }
        int start = step + offset;
        for (int idx = start; idx < n; idx += step) {
            int prev = src[idx - step];
            int cur = src[idx];
            if (cur < prev) {
                flag[idx] = 1;
            } else if (cur - prev > step) {
                flag[idx] = 0;
            }
        }
    }

    int acc = 0;
    for (int i = 0; i < n; ++i) {
        if (flag[i] == 0) {
            acc += src[i];
        } else if ((i % 3) == 0) {
            acc += src[i] / 2;
        }
    }
    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditional_reduce(const int *src, int n, int max_step, int *flag)
{
    if (n <= 0) {
        return 0;
    }
    if (max_step < 2) {
        max_step = 2;
    }
    if (max_step > n - 1) {
        max_step = n - 1;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(flag + i, vzero, vl);
        i += (int)vl;
    }

    for (int step = 2; step <= max_step; ++step) {
        int offset = src[step - 1] % step;
        if (offset < 0) {
            offset += step;
        }
        int idx = step + offset;
        ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

        while (idx < n) {
            int remain = (n - idx + step - 1) / step;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remain);

            vint32m1_t vprev = __riscv_vlse32_v_i32m1(src + idx - step, byte_stride, vl);
            vint32m1_t vcur = __riscv_vlse32_v_i32m1(src + idx, byte_stride, vl);
            vint32m1_t vflag = __riscv_vlse32_v_i32m1(flag + idx, byte_stride, vl);

            int prev_buf[vl];
            int cur_buf[vl];
            int flag_buf[vl];

            __riscv_vse32_v_i32m1(prev_buf, vprev, vl);
            __riscv_vse32_v_i32m1(cur_buf, vcur, vl);
            __riscv_vse32_v_i32m1(flag_buf, vflag, vl);

            for (size_t lane = 0; lane < vl; ++lane) {
                int prev = prev_buf[lane];
                int cur = cur_buf[lane];
                if (cur < prev) {
                    flag_buf[lane] = 1;
                } else if (cur - prev > step) {
                    flag_buf[lane] = 0;
                }
            }

            vint32m1_t vout = __riscv_vle32_v_i32m1(flag_buf, vl);
            __riscv_vsse32_v_i32m1(flag + idx, byte_stride, vout, vl);

            idx += (int)vl * step;
        }
    }

    size_t n_s = (size_t)n;

    size_t vl0 = __riscv_vsetvl_e32m1(n_s);
    vint32m1_t vsum0 = __riscv_vmv_v_x_i32m1(0, vl0);
    vint32m1_t vzero0 = __riscv_vmv_v_x_i32m1(0, vl0);

    size_t i0 = 0;
    size_t limit0 = n_s - (n_s % vl0);
    for (; i0 < limit0; i0 += vl0) {
        vint32m1_t vsrc = __riscv_vle32_v_i32m1(src + i0, vl0);
        vint32m1_t vflag = __riscv_vle32_v_i32m1(flag + i0, vl0);
        vbool32_t m_flag0 = __riscv_vmseq_vx_i32m1_b32(vflag, 0, vl0);
        vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero0, vsrc, m_flag0, vl0);
        vsum0 = __riscv_vadd_vv_i32m1(vsum0, vsel, vl0);
    }

    vint32m1_t vred0 = __riscv_vredsum_vs_i32m1_i32m1(vsum0, vzero0, vl0);
    int acc0 = 0;
    __riscv_vse32_v_i32m1(&acc0, vred0, 1);
    for (; i0 < n_s; ++i0) {
        if (flag[i0] == 0) {
            acc0 += src[i0];
        }
    }

    size_t count = (n_s + 2u) / 3u;
    size_t vl1 = __riscv_vsetvl_e32m1(count);
    vint32m1_t vsum1 = __riscv_vmv_v_x_i32m1(0, vl1);
    vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, vl1);

    size_t k = 0;
    size_t limit1 = count - (count % vl1);
    for (; k < limit1; k += vl1) {
        size_t idx = k * 3u;
        vint32m1_t vsrc = __riscv_vlse32_v_i32m1(src + idx, 12, vl1);
        vint32m1_t vflag = __riscv_vlse32_v_i32m1(flag + idx, 12, vl1);

        vbool32_t m_flag_nz = __riscv_vmsne_vx_i32m1_b32(vflag, 0, vl1);
        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vsrc, 0, vl1);

        vint32m1_t vsrc_p1 = __riscv_vadd_vx_i32m1(vsrc, 1, vl1);
        vint32m1_t vsrc_adj = __riscv_vmerge_vvm_i32m1(vsrc, vsrc_p1, m_neg, vl1);
        vint32m1_t vdiv2 = __riscv_vsra_vx_i32m1(vsrc_adj, 1, vl1);

        vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero1, vdiv2, m_flag_nz, vl1);
        vsum1 = __riscv_vadd_vv_i32m1(vsum1, vsel, vl1);
    }

    vint32m1_t vred1 = __riscv_vredsum_vs_i32m1_i32m1(vsum1, vzero1, vl1);
    int acc1 = 0;
    __riscv_vse32_v_i32m1(&acc1, vred1, 1);
    for (; k < count; ++k) {
        size_t idx = k * 3u;
        if (flag[idx] != 0) {
            acc1 += src[idx] / 2;
        }
    }

    return acc0 + acc1;
}
