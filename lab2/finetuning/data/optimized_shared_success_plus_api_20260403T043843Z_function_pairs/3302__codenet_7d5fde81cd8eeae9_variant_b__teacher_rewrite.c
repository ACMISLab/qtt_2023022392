/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3302
 * Dataset record id: teacher::codenet_7d5fde81cd8eeae9_variant_b::grounded_direct_v1
 * sample_id: codenet_7d5fde81cd8eeae9_variant_b
 * split: train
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
int block_neighborhood_gcd_filter(const int *src, int *dst, int rows, int cols, int stride) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    int checksum = 0;
    int br = 0;
    while (br < rows) {
        int bc = 0;
        while (bc < cols) {
            int r = br;
            while (r < br + 2 && r < rows) {
                int c = bc;
                while (c < bc + 2 && c < cols) {
                    int top = (r > 0) ? (r - 1) : r;
                    int bottom = (r + 1 < rows) ? (r + 1) : r;
                    int left = (c > 0) ? (c - 1) : c;
                    int right = (c + 1 < cols) ? (c + 1) : c;

                    int sum = 0;
                    int rr = top;
                    while (rr <= bottom) {
                        int cc = left;
                        while (cc <= right) {
                            sum += src[rr * stride + cc];
                            cc++;
                        }
                        rr++;
                    }

                    int x = (sum >= 0) ? sum : -sum;
                    int center = src[r * stride + c];
                    int y = (center >= 0) ? center : -center;
                    int g = 1;

                    if (x == 0 && y == 0) {
                        g = 1;
                    } else if (x == 0) {
                        g = y;
                    } else if (y == 0) {
                        g = x;
                    } else {
                        while (x != y) {
                            int diff = x - y;
                            if (diff > 0) {
                                x = diff;
                            } else {
                                y = -diff;
                            }
                        }
                        g = x;
                    }

                    dst[r * stride + c] = sum / g;
                    checksum += dst[r * stride + c];
                    c++;
                }
                r++;
            }
            bc += 2;
        }
        br += 2;
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_neighborhood_gcd_filter(const int *src, int *dst, int rows, int cols, int stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    int checksum = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    if (vlmax == 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int top = (r > 0) ? (r - 1) : r;
        int bottom = (r + 1 < rows) ? (r + 1) : r;
        const int *row_center = src + r * stride;
        int *row_dst = dst + r * stride;

        if (cols >= 1) {
            int c = 0;
            int left = 0;
            int right = (cols > 1) ? 1 : 0;
            int sum = 0;
            for (int rr = top; rr <= bottom; ++rr) {
                const int *row_rr = src + rr * stride;
                for (int cc = left; cc <= right; ++cc) {
                    sum += row_rr[cc];
                }
            }

            int x = (sum >= 0) ? sum : -sum;
            int center = row_center[c];
            int y = (center >= 0) ? center : -center;
            int g = 1;

            if (x == 0 && y == 0) {
                g = 1;
            } else if (x == 0) {
                g = y;
            } else if (y == 0) {
                g = x;
            } else {
                while (x != y) {
                    int diff = x - y;
                    if (diff > 0) {
                        x = diff;
                    } else {
                        y = -diff;
                    }
                }
                g = x;
            }

            row_dst[c] = sum / g;
            checksum += row_dst[c];
        }

        int mid_start = 1;
        int mid_end = cols - 1;
        int c = mid_start;
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vchk = vzero;

        while (c + (int)vlmax <= mid_end) {
            vint32m1_t vsum = vzero;

            for (int rr = top; rr <= bottom; ++rr) {
                const int *base = src + rr * stride + (c - 1);
                vint32m1_t vleft = __riscv_vle32_v_i32m1(base, vlmax);
                vint32m1_t vcenter = __riscv_vle32_v_i32m1(base + 1, vlmax);
                vint32m1_t vright = __riscv_vle32_v_i32m1(base + 2, vlmax);
                vint32m1_t vtmp = __riscv_vadd_vv_i32m1(vleft, vcenter, vlmax);
                vtmp = __riscv_vadd_vv_i32m1(vtmp, vright, vlmax);
                vsum = __riscv_vadd_vv_i32m1(vsum, vtmp, vlmax);
            }

            vint32m1_t vcen = __riscv_vle32_v_i32m1(row_center + c, vlmax);

            vbool32_t msum_neg = __riscv_vmslt_vx_i32m1_b32(vsum, 0, vlmax);
            vint32m1_t vx =
                __riscv_vmerge_vvm_i32m1(vsum, __riscv_vneg_v_i32m1(vsum, vlmax), msum_neg, vlmax);
            vbool32_t mcen_neg = __riscv_vmslt_vx_i32m1_b32(vcen, 0, vlmax);
            vint32m1_t vy =
                __riscv_vmerge_vvm_i32m1(vcen, __riscv_vneg_v_i32m1(vcen, vlmax), mcen_neg, vlmax);

            vbool32_t mx0 = __riscv_vmseq_vx_i32m1_b32(vx, 0, vlmax);
            vbool32_t my0 = __riscv_vmseq_vx_i32m1_b32(vy, 0, vlmax);
            vbool32_t mboth0 = __riscv_vmand_mm_b32(mx0, my0, vlmax);
            vx = __riscv_vmerge_vxm_i32m1(vx, 1, mboth0, vlmax);

            vint32m1_t a = vx;
            vint32m1_t b = vy;
            while (1) {
                vbool32_t mb = __riscv_vmsne_vx_i32m1_b32(b, 0, vlmax);
                if (__riscv_vcpop_m_b32(mb, vlmax) == 0) {
                    break;
                }
                vint32m1_t r0 = __riscv_vrem_vv_i32m1(a, b, vlmax);
                a = __riscv_vmerge_vvm_i32m1(a, b, mb, vlmax);
                b = __riscv_vmerge_vvm_i32m1(b, r0, mb, vlmax);
            }

            vint32m1_t vout = __riscv_vdiv_vv_i32m1(vsum, a, vlmax);
            __riscv_vse32_v_i32m1((int32_t *)(row_dst + c), vout, vlmax);
            vchk = __riscv_vadd_vv_i32m1(vchk, vout, vlmax);
            c += (int)vlmax;
        }

        vint32m1_t vtotal = __riscv_vredsum_vs_i32m1_i32m1(vchk, vzero, vlmax);
        checksum += __riscv_vmv_x_s_i32m1_i32(vtotal);

        while (c < mid_end) {
            int sum = 0;
            for (int rr = top; rr <= bottom; ++rr) {
                const int *base = src + rr * stride + (c - 1);
                sum += base[0] + base[1] + base[2];
            }

            int x = (sum >= 0) ? sum : -sum;
            int center = row_center[c];
            int y = (center >= 0) ? center : -center;
            int g = 1;

            if (x == 0 && y == 0) {
                g = 1;
            } else if (x == 0) {
                g = y;
            } else if (y == 0) {
                g = x;
            } else {
                int a = x;
                int b = y;
                while (b != 0) {
                    int r0 = a % b;
                    a = b;
                    b = r0;
                }
                g = a;
            }

            row_dst[c] = sum / g;
            checksum += row_dst[c];
            ++c;
        }

        if (cols > 1) {
            int c = cols - 1;
            int left = c - 1;
            int right = c;
            int sum = 0;
            for (int rr = top; rr <= bottom; ++rr) {
                const int *row_rr = src + rr * stride;
                for (int cc = left; cc <= right; ++cc) {
                    sum += row_rr[cc];
                }
            }

            int x = (sum >= 0) ? sum : -sum;
            int center = row_center[c];
            int y = (center >= 0) ? center : -center;
            int g = 1;

            if (x == 0 && y == 0) {
                g = 1;
            } else if (x == 0) {
                g = y;
            } else if (y == 0) {
                g = x;
            } else {
                while (x != y) {
                    int diff = x - y;
                    if (diff > 0) {
                        x = diff;
                    } else {
                        y = -diff;
                    }
                }
                g = x;
            }

            row_dst[c] = sum / g;
            checksum += row_dst[c];
        }
    }

    return checksum;
}
