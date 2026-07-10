/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6777
 * Dataset record id: teacher::codenet_46dbd77b958bcd95_variant_b::grounded_direct_v1
 * sample_id: codenet_46dbd77b958bcd95_variant_b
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
void block_neighborhood_gcd(const int *src, int rows, int cols, int block_h, int block_w, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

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

            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int acc = 0;
                    int rr = r - 1;

                    while (rr <= r + 1) {
                        int cc = c - 1;
                        while (cc <= c + 1) {
                            if (rr >= br && rr < r_end && cc >= bc && cc < c_end) {
                                int v = src[rr * cols + cc];
                                if (v < 0) {
                                    v = -v;
                                }

                                if (acc == 0) {
                                    acc = v;
                                } else {
                                    int a = acc;
                                    int b = v;
                                    while (b != 0) {
                                        int t = a % b;
                                        a = b;
                                        b = t;
                                    }
                                    acc = a;
                                }
                            }
                            cc++;
                        }
                        rr++;
                    }

                    dst[r * cols + c] = acc;
                    c++;
                }
                r++;
            }

            bc += block_w;
        }

        br += block_h;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_neighborhood_gcd(const int *src, int rows, int cols, int block_h, int block_w, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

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

            for (int r = br; r < r_end; ++r) {
                int c = bc;
                while (c < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
                    vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);

                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        if (rr < br || rr >= r_end) {
                            continue;
                        }

                        const int *row_ptr = src + rr * cols;
                        vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);

                        int32_t left_ins = 0;
                        if (c > bc) {
                            left_ins = row_ptr[c - 1];
                        }
                        vint32m1_t vleft = __riscv_vslide1up_vx_i32m1(vcur, left_ins, vl);

                        int32_t right_ins = 0;
                        if (c + (int)vl < c_end) {
                            right_ins = row_ptr[c + (int)vl];
                        }
                        vint32m1_t vright = __riscv_vslide1down_vx_i32m1(vcur, right_ins, vl);

                        {
                            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vleft, 0, vl);
                            vint32m1_t vneg = __riscv_vneg_v_i32m1(vleft, vl);
                            vleft = __riscv_vmerge_vvm_i32m1(vleft, vneg, mneg, vl);
                        }
                        {
                            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vcur, 0, vl);
                            vint32m1_t vneg = __riscv_vneg_v_i32m1(vcur, vl);
                            vcur = __riscv_vmerge_vvm_i32m1(vcur, vneg, mneg, vl);
                        }
                        {
                            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vright, 0, vl);
                            vint32m1_t vneg = __riscv_vneg_v_i32m1(vright, vl);
                            vright = __riscv_vmerge_vvm_i32m1(vright, vneg, mneg, vl);
                        }

                        for (int k = 0; k < 3; ++k) {
                            vint32m1_t b = (k == 0) ? vleft : (k == 1) ? vcur : vright;
                            vint32m1_t a = acc;
                            while (1) {
                                vbool32_t m = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
                                if (__riscv_vcpop_m_b32(m, vl) == 0) {
                                    break;
                                }
                                vint32m1_t r0 = __riscv_vrem_vv_i32m1_m(m, a, b, vl);
                                a = __riscv_vmerge_vvm_i32m1(a, b, m, vl);
                                b = __riscv_vmerge_vvm_i32m1(b, r0, m, vl);
                            }
                            acc = a;
                        }
                    }

                    __riscv_vse32_v_i32m1((int32_t *)(dst + r * cols + c), acc, vl);
                    c += (int)vl;
                }
            }

            bc += block_w;
        }

        br += block_h;
    }
}
