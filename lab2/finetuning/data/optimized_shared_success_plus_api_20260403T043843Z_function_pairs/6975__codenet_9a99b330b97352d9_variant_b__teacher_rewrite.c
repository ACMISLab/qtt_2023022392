/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6975
 * Dataset record id: teacher::codenet_9a99b330b97352d9_variant_b::grounded_direct_v1
 * sample_id: codenet_9a99b330b97352d9_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int build_neighborhood_decade_map(const int *matrix, int rows, int cols, int in_stride, int *decade_map, int out_stride) {
    int total_layers = 0;

    if (!matrix || !decade_map || rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            decade_map[r * out_stride + c] = 0;
        }
    }

    for (int br = 1; br < rows - 1; br += 2) {
        for (int bc = 1; bc < cols - 1; bc += 2) {
            int r_end = br + 2;
            int c_end = bc + 2;
            if (r_end > rows - 1) r_end = rows - 1;
            if (c_end > cols - 1) c_end = cols - 1;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    long long neighborhood_sum = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        const int *row_ptr = matrix + (r + dr) * in_stride + (c - 1);
                        neighborhood_sum += (long long)row_ptr[0] + (long long)row_ptr[1] + (long long)row_ptr[2];
                    }

                    long long magnitude = neighborhood_sum < 0 ? -neighborhood_sum : neighborhood_sum;
                    int layers = 1;

                    for (long long base = 10; magnitude >= base; base *= 10) {
                        ++layers;
                        if (base > 922337203685477580LL) {
                            break;
                        }
                    }

                    decade_map[r * out_stride + c] = layers;
                    total_layers += layers;
                }
            }
        }
    }

    return total_layers;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_neighborhood_decade_map(const int *matrix, int rows, int cols, int in_stride, int *decade_map, int out_stride)
{
    if (!matrix || !decade_map || rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int *out_row = decade_map + r * out_stride;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(out_row + c, vz, vl);
            c += (int)vl;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint64m2_t layers_acc = __riscv_vmv_v_x_i64m2(0, vlmax);

    if (rows >= 3 && cols >= 3) {
        for (int r = 1; r < rows - 1; ++r) {
            const int *row_up = matrix + (r - 1) * in_stride;
            const int *row_mid = matrix + r * in_stride;
            const int *row_dn = matrix + (r + 1) * in_stride;
            int *out_row = decade_map + r * out_stride;

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                const int *up_ptr = row_up + (c - 1);
                const int *mid_ptr = row_mid + (c - 1);
                const int *dn_ptr = row_dn + (c - 1);

                vint32m1_t up0 = __riscv_vle32_v_i32m1(up_ptr, vl);
                vint32m1_t up1 = __riscv_vle32_v_i32m1(up_ptr + 1, vl);
                vint32m1_t up2 = __riscv_vle32_v_i32m1(up_ptr + 2, vl);

                vint32m1_t mid0 = __riscv_vle32_v_i32m1(mid_ptr, vl);
                vint32m1_t mid1 = __riscv_vle32_v_i32m1(mid_ptr + 1, vl);
                vint32m1_t mid2 = __riscv_vle32_v_i32m1(mid_ptr + 2, vl);

                vint32m1_t dn0 = __riscv_vle32_v_i32m1(dn_ptr, vl);
                vint32m1_t dn1 = __riscv_vle32_v_i32m1(dn_ptr + 1, vl);
                vint32m1_t dn2 = __riscv_vle32_v_i32m1(dn_ptr + 2, vl);

                vint64m2_t sum = __riscv_vwadd_vv_i64m2(up0, up1, vl);
                sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(up2, vl), vl);

                vint64m2_t tmp = __riscv_vwadd_vv_i64m2(mid0, mid1, vl);
                tmp = __riscv_vadd_vv_i64m2(tmp, __riscv_vsext_vf2_i64m2(mid2, vl), vl);
                sum = __riscv_vadd_vv_i64m2(sum, tmp, vl);

                tmp = __riscv_vwadd_vv_i64m2(dn0, dn1, vl);
                tmp = __riscv_vadd_vv_i64m2(tmp, __riscv_vsext_vf2_i64m2(dn2, vl), vl);
                sum = __riscv_vadd_vv_i64m2(sum, tmp, vl);

                vint64m2_t sign = __riscv_vsra_vx_i64m2(sum, 63, vl);
                vint64m2_t mag = __riscv_vsub_vv_i64m2(__riscv_vxor_vv_i64m2(sum, sign, vl), sign, vl);

                vint32m1_t layers = __riscv_vmv_v_x_i32m1(1, vl);
                {
                    vbool32_t m;
                    m = __riscv_vmsge_vx_i64m2_b32(mag, 10LL, vl);
                    layers = __riscv_vadd_vx_i32m1_m(m, layers, 1, vl);
                    m = __riscv_vmsge_vx_i64m2_b32(mag, 100LL, vl);
                    layers = __riscv_vadd_vx_i32m1_m(m, layers, 1, vl);
                    m = __riscv_vmsge_vx_i64m2_b32(mag, 1000LL, vl);
                    layers = __riscv_vadd_vx_i32m1_m(m, layers, 1, vl);
                    m = __riscv_vmsge_vx_i64m2_b32(mag, 10000LL, vl);
                    layers = __riscv_vadd_vx_i32m1_m(m, layers, 1, vl);
                    m = __riscv_vmsge_vx_i64m2_b32(mag, 100000LL, vl);
                    layers = __riscv_vadd_vx_i32m1_m(m, layers, 1, vl);
                    m = __riscv_vmsge_vx_i64m2_b32(mag, 1000000LL, vl);
                    layers = __riscv_vadd_vx_i32m1_m(m, layers, 1, vl);
                    m = __riscv_vmsge_vx_i64m2_b32(mag, 10000000LL, vl);
                    layers = __riscv_vadd_vx_i32m1_m(m, layers, 1, vl);
                    m = __riscv_vmsge_vx_i64m2_b32(mag, 100000000LL, vl);
                    layers = __riscv_vadd_vx_i32m1_m(m, layers, 1, vl);
                    m = __riscv_vmsge_vx_i64m2_b32(mag, 1000000000LL, vl);
                    layers = __riscv_vadd_vx_i32m1_m(m, layers, 1, vl);
                    m = __riscv_vmsge_vx_i64m2_b32(mag, 10000000000LL, vl);
                    layers = __riscv_vadd_vx_i32m1_m(m, layers, 1, vl);
                }

                __riscv_vse32_v_i32m1(out_row + c, layers, vl);
                layers_acc = __riscv_vadd_vv_i64m2(layers_acc, __riscv_vsext_vf2_i64m2(layers, vl), vl);

                c += (int)vl;
            }
        }
    }

    vint64m1_t zero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(layers_acc, zero, vlmax);
    long long total_layers = (long long)__riscv_vmv_x_s_i64m1_i64(red);
    return (int)total_layers;
}
