/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6701
 * Dataset record id: teacher::codenet_2ddbf696384781f2_variant_a::grounded_direct_v1
 * sample_id: codenet_2ddbf696384781f2_variant_a
 * split: val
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
int stride_gate_prefix(const int *x, int n, int cutoff, int *gate, int *prefix, long long *accepted_sum) {
    if (x == 0 || gate == 0 || prefix == 0 || n <= 0) {
        if (accepted_sum) {
            *accepted_sum = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        gate[i] = 0;
        prefix[i] = 0;
    }

    int count = 0;
    long long sum = 0;

    for (int i = 0; i < n; ++i) {
        if (gate[i] < 0) {
            prefix[i] = count;
            continue;
        }

        int cur = x[i];
        int prev = (i > 0) ? x[i - 1] : cur;

        if (cur >= cutoff && cur >= prev) {
            gate[i] = 1;
            ++count;
            sum += cur;

            int step = (i % 7) + 2;
            for (int j = i + step; j < n; j += step) {
                if (gate[j] == 0 && x[j] < cur) {
                    gate[j] = -1;
                }
            }
        } else {
            gate[i] = 0;
        }

        prefix[i] = count;
    }

    for (int i = 0; i < n; ++i) {
        if (gate[i] < 0) {
            gate[i] = 0;
        }
    }

    if (accepted_sum) {
        *accepted_sum = sum;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_gate_prefix(const int *x, int n, int cutoff, int *gate, int *prefix, long long *accepted_sum)
{
    if (x == 0 || gate == 0 || prefix == 0 || n <= 0) {
        if (accepted_sum) {
            *accepted_sum = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(gate + i, vzero, vl);
        __riscv_vse32_v_i32m1(prefix + i, vzero, vl);
        i += (int)vl;
    }

    int count = 0;
    long long sum = 0;

    for (int i = 0; i < n; ++i) {
        if (gate[i] < 0) {
            prefix[i] = count;
            continue;
        }

        int cur = x[i];
        int prev = (i > 0) ? x[i - 1] : cur;

        if (cur >= cutoff && cur >= prev) {
            gate[i] = 1;
            ++count;
            sum += (long long)cur;

            if (cur != (-2147483647 - 1)) {
                int step = (i % 7) + 2;
                int cur_minus_1 = cur - 1;
                long byte_stride = (long)step * (long)sizeof(int);

                for (int j = i + step; j < n; ) {
                    int remaining = 1 + (n - 1 - j) / step;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                    vint32m1_t vx = __riscv_vlse32_v_i32m1(x + j, byte_stride, vl);
                    vint32m1_t vg = __riscv_vlse32_v_i32m1(gate + j, byte_stride, vl);

                    vbool32_t m_ge = __riscv_vmsgt_vx_i32m1_b32(vx, cur_minus_1, vl);
                    vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t vge01 = __riscv_vmerge_vxm_i32m1(vz, 1, m_ge, vl);
                    vint32m1_t vtmp = __riscv_vadd_vx_i32m1(vge01, -1, vl);
                    vint32m1_t vlt01 = __riscv_vmul_vx_i32m1(vtmp, -1, vl);
                    vbool32_t m_lt = __riscv_vmsgt_vx_i32m1_b32(vlt01, 0, vl);

                    vbool32_t m_gate0 = __riscv_vmseq_vx_i32m1_b32(vg, 0, vl);
                    vbool32_t m_set = __riscv_vmand_mm_b32(m_gate0, m_lt, vl);
                    vint32m1_t vnew = __riscv_vmerge_vxm_i32m1(vg, -1, m_set, vl);
                    __riscv_vsse32_v_i32m1(gate + j, byte_stride, vnew, vl);

                    j += (int)vl * step;
                }
            }
        } else {
            gate[i] = 0;
        }

        prefix[i] = count;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vg = __riscv_vle32_v_i32m1(gate + i, vl);
        vbool32_t m_nonneg = __riscv_vmsgt_vx_i32m1_b32(vg, -1, vl);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vnn01 = __riscv_vmerge_vxm_i32m1(vz, 1, m_nonneg, vl);
        vint32m1_t vtmp = __riscv_vadd_vx_i32m1(vnn01, -1, vl);
        vint32m1_t vinv = __riscv_vmul_vx_i32m1(vtmp, -1, vl);
        vint32m1_t vout = __riscv_vadd_vv_i32m1(vg, vinv, vl);
        __riscv_vse32_v_i32m1(gate + i, vout, vl);
        i += (int)vl;
    }

    if (accepted_sum) {
        *accepted_sum = sum;
    }
    return count;
}
