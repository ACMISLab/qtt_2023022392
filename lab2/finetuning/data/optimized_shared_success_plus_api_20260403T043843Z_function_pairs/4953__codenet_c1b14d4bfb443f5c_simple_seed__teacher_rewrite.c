/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4953
 * Dataset record id: teacher::codenet_c1b14d4bfb443f5c_simple_seed::grounded_direct_v1
 * sample_id: codenet_c1b14d4bfb443f5c_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
void solve(int rr, int r, int c, const int *a, int *cmax) {
    if (rr != 0) {
        return;
    }
    int sum = 0;
    int count = 0;
    int total = r * c;
    for (int k = 0; k < total; ++k) {
        int col = k / r;
        int row = k - col * r;
        if (*(a + row * c + col) != 0) {
            ++count;
        }
        if (row == r - 1) {
            int other = r - count;
            sum += (count > other) ? count : other;
            count = 0;
        }
    }
    if (sum > *cmax) {
        *cmax = sum;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void solve(int rr, int r, int c, const int *a, int *cmax)
{
    if (rr != 0) {
        return;
    }

    size_t col_count = (c > 0) ? (size_t)c : 0;
    int *counts = (int *)__builtin_alloca(col_count * sizeof(int));
    for (int j = 0; j < c; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - j));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(counts + j, vz, vl);
        j += (int)vl;
    }

    for (int i = 0; i < r; ++i) {
        const int *rowp = a + (size_t)i * (size_t)c;
        int j = 0;
        while (j < c) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(c - j));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(rowp + j), vl);
            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            vint32m1_t vcnt = __riscv_vle32_v_i32m1((const int32_t *)(counts + j), vl);
            vcnt = __riscv_vadd_vx_i32m1_m(m_nz, vcnt, 1, vl);
            __riscv_vse32_v_i32m1(counts + j, vcnt, vl);
            j += (int)vl;
        }
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int col = 0; col < c; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - col));
        vint32m1_t vcnt = __riscv_vle32_v_i32m1((const int32_t *)(counts + col), vl);
        vint32m1_t vr = __riscv_vmv_v_x_i32m1(r, vl);
        vint32m1_t vother = __riscv_vsub_vv_i32m1(vr, vcnt, vl);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vcnt, vother, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vmax, vl);
        col += (int)vl;
    }
    vint32m1_t vinit0 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vinit0, vlmax);
    int sum = __riscv_vmv_x_s_i32m1_i32(vred);

    if (sum > *cmax) {
        *cmax = sum;
    }
}
