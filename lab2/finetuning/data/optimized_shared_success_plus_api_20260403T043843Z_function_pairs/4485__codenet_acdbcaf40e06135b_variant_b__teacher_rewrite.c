/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4485
 * Dataset record id: teacher::codenet_acdbcaf40e06135b_variant_b::grounded_direct_v1
 * sample_id: codenet_acdbcaf40e06135b_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int block_neighbor_gcd_mix(const int *src, int *dst, int rows, int cols, int block_h, int block_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            dst[r * cols + c] = src[r * cols + c];
            c++;
        }
        r++;
    }

    int checksum = 0;
    int br = 0;
    while (br < rows) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            long long block_sum = 0;
            r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    block_sum += src[r * cols + c];
                    c++;
                }
                r++;
            }

            long long block_mag = block_sum < 0 ? -block_sum : block_sum;

            r = br + 1;
            while (r + 1 < r_end) {
                int c = bc + 1;
                while (c + 1 < c_end) {
                    int idx = r * cols + c;
                    long long neighbor_sum =
                        (long long)src[idx - cols] +
                        (long long)src[idx + cols] +
                        (long long)src[idx - 1] +
                        (long long)src[idx + 1];

                    long long a = block_mag;
                    long long b = neighbor_sum < 0 ? -neighbor_sum : neighbor_sum;
                    long long g;

                    if (a == 0) {
                        g = b;
                    } else if (b == 0) {
                        g = a;
                    } else {
                        while (a != 0 && b != 0) {
                            if (a > b) {
                                a %= b;
                            } else {
                                b %= a;
                            }
                        }
                        g = a + b;
                    }

                    dst[idx] = src[idx] + (int)g;
                    checksum += dst[idx];
                    c++;
                }
                r++;
            }

            bc = c_end;
        }

        br = r_end;
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_neighbor_gcd_mix(const int *src, int *dst, int rows, int cols, int block_h, int block_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(src + base + c, vl);
            __riscv_vse32_v_i32m1(dst + base + c, v, vl);
            c += (int)vl;
        }
    }

    int checksum = 0;
    int br = 0;
    while (br < rows) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            long long block_sum = 0;
            int block_len = c_end - bc;
            for (int r = br; r < r_end; ++r) {
                const int *rowp = src + r * cols + bc;
                int cc = 0;
                size_t vlacc = __riscv_vsetvl_e32m1((size_t)block_len);
                vint64m2_t vacc64 = __riscv_vmv_v_x_i64m2(0, vlacc);

                while (cc < block_len) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_len - cc));
                    vint32m1_t v = __riscv_vle32_v_i32m1(rowp + cc, vl);
                    vacc64 = __riscv_vadd_vv_i64m2(vacc64, __riscv_vsext_vf2_i64m2(v, vl), vl);
                    cc += (int)vl;
                }

                vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlacc);
                vint64m1_t vred64 = __riscv_vredsum_vs_i64m2_i64m1(vacc64, vzero64, vlacc);
                block_sum += __riscv_vmv_x_s_i64m1_i64(vred64);
            }

            unsigned long long block_mag = (block_sum < 0) ? (unsigned long long)(-block_sum) : (unsigned long long)block_sum;

            for (int r = br + 1; r + 1 < r_end; ++r) {
                int row_base = r * cols;
                int interior_start = bc + 1;
                int interior_end = c_end - 1;
                int interior_len = interior_end - interior_start;
                int c = interior_start;

                if (interior_len <= 0) {
                    continue;
                }

                size_t vlacc = __riscv_vsetvl_e32m1((size_t)interior_len);
                vint32m1_t vck = __riscv_vmv_v_x_i32m1(0, vlacc);

                while (c < interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
                    const int *base = src + row_base + c;

                    vint32m1_t vcenter = __riscv_vle32_v_i32m1(base, vl);
                    vint32m1_t vtop = __riscv_vle32_v_i32m1(base - cols, vl);
                    vint32m1_t vbot = __riscv_vle32_v_i32m1(base + cols, vl);
                    vint32m1_t vleft = __riscv_vle32_v_i32m1(base - 1, vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1(base + 1, vl);

                    vint64m2_t vns64 = __riscv_vsext_vf2_i64m2(vtop, vl);
                    vns64 = __riscv_vadd_vv_i64m2(vns64, __riscv_vsext_vf2_i64m2(vbot, vl), vl);
                    vns64 = __riscv_vadd_vv_i64m2(vns64, __riscv_vsext_vf2_i64m2(vleft, vl), vl);
                    vns64 = __riscv_vadd_vv_i64m2(vns64, __riscv_vsext_vf2_i64m2(vright, vl), vl);

                    vint64m2_t sign64 = __riscv_vsra_vx_i64m2(vns64, 63, vl);
                    vint64m2_t x64 = __riscv_vxor_vv_i64m2(vns64, sign64, vl);
                    vint64m2_t vabs64 = __riscv_vsub_vv_i64m2(x64, sign64, vl);
                    vuint64m2_t vb = __riscv_vreinterpret_v_i64m2_u64m2(vabs64);

                    vuint64m2_t vg;
                    if (block_mag == 0ull) {
                        vg = vb;
                    } else if (block_mag == 1ull) {
                        vg = __riscv_vmv_v_x_u64m2(1ull, vl);
                    } else {
                        vuint64m2_t a = __riscv_vmv_v_x_u64m2(block_mag, vl);
                        vuint64m2_t b = vb;
                        vbool32_t active = __riscv_vmsne_vx_u64m2_b32(b, 0ull, vl);

                        for (int iter = 0; iter < 96; ++iter) {
                            vbool32_t a_ge_b = __riscv_vmsgeu_vv_u64m2_b32(a, b, vl);
                            vbool32_t do_a = __riscv_vmand_mm_b32(active, a_ge_b, vl);

                            vbool32_t b_gt_a = __riscv_vmsgtu_vv_u64m2_b32(b, a, vl);
                            vbool32_t do_b = __riscv_vmand_mm_b32(active, b_gt_a, vl);

                            vuint64m2_t a_mod = __riscv_vremu_vv_u64m2(a, b, vl);
                            vuint64m2_t b_mod = __riscv_vremu_vv_u64m2(b, a, vl);

                            a = __riscv_vmerge_vvm_u64m2(a, a_mod, do_a, vl);
                            b = __riscv_vmerge_vvm_u64m2(b, b_mod, do_b, vl);

                            vbool32_t a_nz = __riscv_vmsne_vx_u64m2_b32(a, 0ull, vl);
                            vbool32_t b_nz = __riscv_vmsne_vx_u64m2_b32(b, 0ull, vl);
                            active = __riscv_vmand_mm_b32(a_nz, b_nz, vl);
                        }

                        vg = __riscv_vadd_vv_u64m2(a, b, vl);
                    }

                    vuint32m1_t vg32u = __riscv_vnsrl_wx_u32m1(vg, 0, vl);
                    vint32m1_t vg32 = __riscv_vreinterpret_v_u32m1_i32m1(vg32u);
                    vint32m1_t vdst = __riscv_vadd_vv_i32m1(vcenter, vg32, vl);
                    __riscv_vse32_v_i32m1(dst + row_base + c, vdst, vl);

                    vck = __riscv_vadd_vv_i32m1(vck, vdst, vl);
                    c += (int)vl;
                }

                vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlacc);
                vint32m1_t vred32 = __riscv_vredsum_vs_i32m1_i32m1(vck, vzero32, vlacc);
                checksum += (int)__riscv_vmv_x_s_i32m1_i32(vred32);
            }

            bc = c_end;
        }

        br = r_end;
    }

    return checksum;
}
