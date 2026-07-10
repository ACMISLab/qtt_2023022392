/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6612
 * Dataset record id: teacher::codenet_012f71c92efb39f8_variant_a::grounded_direct_v1
 * sample_id: codenet_012f71c92efb39f8_variant_a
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
int periodic_stride_l1_reduce(const int *a, int n, const int *b, int m,
                              int stride_a, int stride_b, int threshold,
                              int *selected_count)
{
    if (a == 0 || b == 0 || n <= 0 || m <= 0) {
        if (selected_count) {
            *selected_count = 0;
        }
        return 0;
    }

    if (stride_a <= 0) {
        stride_a = 1;
    }
    if (stride_b <= 0) {
        stride_b = 1;
    }

    int x = n;
    int y = m;
    while (x != y) {
        if (x < y) {
            x += n;
        } else {
            y += m;
        }
    }

    int lcm = x;
    int ia = 0;
    int ib = 0;
    int t = 0;
    int selected = 0;
    int acc = 0;

    while (t < lcm) {
        int va = *(a + ia);
        int vb = *(b + ib);
        int diff = va - vb;
        if (diff < 0) {
            diff = -diff;
        }

        if (diff >= threshold) {
            acc += diff;
            selected++;
        } else {
            acc += diff >> 1;
        }

        ia += stride_a;
        while (ia >= n) {
            ia -= n;
        }

        ib += stride_b;
        while (ib >= m) {
            ib -= m;
        }

        t++;
    }

    if (selected_count) {
        *selected_count = selected;
    }
    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int periodic_stride_l1_reduce(const int *a, int n, const int *b, int m, int stride_a, int stride_b, int threshold, int *selected_count)
{
    if (a == 0 || b == 0 || n <= 0 || m <= 0) {
        if (selected_count) {
            *selected_count = 0;
        }
        return 0;
    }

    if (stride_a <= 0) {
        stride_a = 1;
    }
    if (stride_b <= 0) {
        stride_b = 1;
    }

    int x = n;
    int y = m;
    while (x != y) {
        if (x < y) {
            x += n;
        } else {
            y += m;
        }
    }

    int lcm = x;
    int ia = 0;
    int ib = 0;
    int t = 0;
    int sa = stride_a;
    int sb = stride_b;
    if (sa >= n) sa %= n;
    if (sb >= m) sb %= m;

    ptrdiff_t byte_stride_a = (ptrdiff_t)sa * (ptrdiff_t)sizeof(int);
    ptrdiff_t byte_stride_b = (ptrdiff_t)sb * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)lcm);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsel = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (t < lcm) {
        int remaining = lcm - t;
        int count_a = (sa == 0) ? remaining : (((n - 1 - ia) / sa) + 1);
        int count_b = (sb == 0) ? remaining : (((m - 1 - ib) / sb) + 1);
        int count = remaining;
        if (count > count_a) count = count_a;
        if (count > count_b) count = count_b;

        size_t vl = __riscv_vsetvl_e32m1((size_t)count);
        const int *pa = a + ia;
        const int *pb = b + ib;

        vint32m1_t va = __riscv_vlse32_v_i32m1(pa, byte_stride_a, vl);
        vint32m1_t vb = __riscv_vlse32_v_i32m1(pb, byte_stride_b, vl);

        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(va, vb, vl);
        vint32m1_t vneg = __riscv_vrsub_vx_i32m1(vdiff, 0, vl);
        vint32m1_t vabs = __riscv_vmax_vv_i32m1(vdiff, vneg, vl);

        vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vabs, threshold, vl);
        vbool32_t mge = __riscv_vmnot_m_b32(mlt, vl);

        vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vabs, 1, vl);
        vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vhalf, vabs, mge, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vadd, vl);
        vsel = __riscv_vadd_vx_i32m1_m(mge, vsel, 1, vl);

        if (sa != 0) {
            ia += (int)(vl * (size_t)sa);
            if (ia >= n) ia -= n;
        }
        if (sb != 0) {
            ib += (int)(vl * (size_t)sb);
            if (ib >= m) ib -= m;
        }
        t += (int)vl;
    }

    vint32m1_t vred_acc = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    vint32m1_t vred_sel = __riscv_vredsum_vs_i32m1_i32m1(vsel, vzero, vlmax);

    int acc = __riscv_vmv_x_s_i32m1_i32(vred_acc);
    int selected = __riscv_vmv_x_s_i32m1_i32(vred_sel);

    if (selected_count) {
        *selected_count = selected;
    }
    return acc;
}
