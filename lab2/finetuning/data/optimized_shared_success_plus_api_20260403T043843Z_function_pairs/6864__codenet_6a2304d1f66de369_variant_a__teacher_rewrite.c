/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6864
 * Dataset record id: teacher::codenet_6a2304d1f66de369_variant_a::grounded_direct_v1
 * sample_id: codenet_6a2304d1f66de369_variant_a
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
int reduce_stride_gcd_if_greater(const int *data, int n, int stride, int gate) {
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    int acc = 0;

    while (i < n) {
        int v = data[i * stride];
        if (v < 0) {
            v = -v;
        }

        if (v > gate) {
            if (acc == 0) {
                acc = v;
            } else {
                int a = acc;
                int b = v;

                if (a < b) {
                    int temp = a;
                    a = b;
                    b = temp;
                }

                while (b != 0) {
                    int r = a % b;
                    a = b;
                    b = r;
                }

                acc = a;
            }
        }

        i++;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_stride_gcd_if_greater(const int *data, int n, int stride, int gate)
{
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int have_vec = 0;
    size_t vl_acc = 0;
    vint32m1_t vacc;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        if (!have_vec) {
            have_vec = 1;
            vl_acc = vl;
            vacc = __riscv_vmv_v_x_i32m1(0, vl_acc);
        }

        vint32m1_t vs = __riscv_vlse32_v_i32m1(data + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(vs, 0, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vs, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vs, vneg, neg, vl);

        vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vabs, gate, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vb = __riscv_vmerge_vvm_i32m1(vzero, vabs, mgt, vl);

        vint32m1_t a = vacc;
        vint32m1_t b = vb;
        vbool32_t a0 = __riscv_vmseq_vx_i32m1_b32(a, 0, vl);
        a = __riscv_vmerge_vvm_i32m1(a, b, a0, vl);
        b = __riscv_vmerge_vvm_i32m1(b, vzero, a0, vl);

        vbool32_t active = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
        vbool32_t mgcd = active;
        while (__riscv_vcpop_m_b32(active, vl) != 0) {
            vint32m1_t rem = __riscv_vrem_vv_i32m1_m(active, a, b, vl);
            a = __riscv_vmerge_vvm_i32m1(a, b, active, vl);
            b = __riscv_vmerge_vvm_i32m1(b, rem, active, vl);
            vbool32_t bnon0 = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
            active = __riscv_vmand_mm_b32(mgcd, bnon0, vl);
        }

        vacc = a;

        i += (int)vl;
    }

    if (!have_vec) {
        return 0;
    }

    int lane_buf[vl_acc];
    __riscv_vse32_v_i32m1(lane_buf, vacc, vl_acc);

    int acc = 0;
    for (size_t lane = 0; lane < vl_acc; ++lane) {
        int v = lane_buf[lane];
        if (v == 0) {
            continue;
        }
        if (acc == 0) {
            acc = v;
            continue;
        }

        int a = acc;
        int b = v;
        if (a < b) {
            int t = a;
            a = b;
            b = t;
        }
        while (b != 0) {
            int r = a % b;
            a = b;
            b = r;
        }
        acc = a;
    }

    return acc;
}
