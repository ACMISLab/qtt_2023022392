/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6868
 * Dataset record id: teacher::codenet_6c88dfc8fab92c05_variant_b::grounded_direct_v1
 * sample_id: codenet_6c88dfc8fab92c05_variant_b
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
void reduce_neighborhood_matrix(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int horiz = src[r][c];
            int vert = src[r][c];

            if (c > 0) {
                horiz += src[r][c - 1];
            }
            if (c + 1 < cols) {
                horiz += src[r][c + 1];
            }
            if (r > 0) {
                vert += src[r - 1][c];
            }
            if (r + 1 < rows) {
                vert += src[r + 1][c];
            }

            if (horiz < 0) {
                horiz = -horiz;
            }
            if (vert < 0) {
                vert = -vert;
            }

            if (horiz == 0) {
                dst[r][c] = vert;
            } else if (vert == 0) {
                dst[r][c] = horiz;
            } else {
                while (horiz != vert) {
                    if (horiz < vert) {
                        vert -= horiz;
                    } else {
                        horiz -= vert;
                    }
                }
                dst[r][c] = horiz;
            }

            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reduce_neighborhood_matrix(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    for (int r = 0; r < rows; ++r) {
        if (cols <= 0) {
            continue;
        }

        if (cols == 1) {
            int horiz = src[r][0];
            int vert = src[r][0];
            if (r > 0) {
                vert += src[r - 1][0];
            }
            if (r + 1 < rows) {
                vert += src[r + 1][0];
            }

            if (horiz < 0) {
                horiz = -horiz;
            }
            if (vert < 0) {
                vert = -vert;
            }

            if (horiz == 0) {
                dst[r][0] = vert;
            } else if (vert == 0) {
                dst[r][0] = horiz;
            } else {
                int a = horiz;
                int b = vert;
                while (b != 0) {
                    int t = a % b;
                    a = b;
                    b = t;
                }
                dst[r][0] = a;
            }
            continue;
        }

        {
            int c = 0;
            int horiz = src[r][c];
            int vert = src[r][c];
            horiz += src[r][c + 1];
            if (r > 0) {
                vert += src[r - 1][c];
            }
            if (r + 1 < rows) {
                vert += src[r + 1][c];
            }

            if (horiz < 0) {
                horiz = -horiz;
            }
            if (vert < 0) {
                vert = -vert;
            }

            if (horiz == 0) {
                dst[r][c] = vert;
            } else if (vert == 0) {
                dst[r][c] = horiz;
            } else {
                int a = horiz;
                int b = vert;
                while (b != 0) {
                    int t = a % b;
                    a = b;
                    b = t;
                }
                dst[r][c] = a;
            }
        }

        int c = 1;
        const int end = cols - 1;
        while (c < end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(end - c));

            vint32m1_t vcur = __riscv_vle32_v_i32m1(&src[r][c], vl);
            vint32m1_t vleft = __riscv_vle32_v_i32m1(&src[r][c - 1], vl);
            vint32m1_t vright = __riscv_vle32_v_i32m1(&src[r][c + 1], vl);

            vint32m1_t vh = __riscv_vadd_vv_i32m1(vcur, vleft, vl);
            vh = __riscv_vadd_vv_i32m1(vh, vright, vl);

            vint32m1_t vv = vcur;
            if (r > 0) {
                vint32m1_t vup = __riscv_vle32_v_i32m1(&src[r - 1][c], vl);
                vv = __riscv_vadd_vv_i32m1(vv, vup, vl);
            }
            if (r + 1 < rows) {
                vint32m1_t vdn = __riscv_vle32_v_i32m1(&src[r + 1][c], vl);
                vv = __riscv_vadd_vv_i32m1(vv, vdn, vl);
            }

            vbool32_t mhneg = __riscv_vmslt_vx_i32m1_b32(vh, 0, vl);
            vbool32_t mvneg = __riscv_vmslt_vx_i32m1_b32(vv, 0, vl);
            vint32m1_t vhabs = __riscv_vneg_v_i32m1(vh, vl);
            vint32m1_t vvabs = __riscv_vneg_v_i32m1(vv, vl);
            vhabs = __riscv_vmerge_vvm_i32m1(vh, vhabs, mhneg, vl);
            vvabs = __riscv_vmerge_vvm_i32m1(vv, vvabs, mvneg, vl);

            vbool32_t mh0 = __riscv_vmseq_vx_i32m1_b32(vhabs, 0, vl);
            vbool32_t mv0 = __riscv_vmseq_vx_i32m1_b32(vvabs, 0, vl);

            vint32m1_t vres = __riscv_vmerge_vvm_i32m1(vhabs, vvabs, mh0, vl);

            vbool32_t mhn0 = __riscv_vmsne_vx_i32m1_b32(vhabs, 0, vl);
            vbool32_t mvn0 = __riscv_vmsne_vx_i32m1_b32(vvabs, 0, vl);
            vbool32_t mgcd = __riscv_vmand_mm_b32(mhn0, mvn0, vl);

            if (__riscv_vcpop_m_b32(mgcd, vl) != 0) {
                vint32m1_t a = vhabs;
                vint32m1_t b = vvabs;
                vbool32_t active = mgcd;
                while (__riscv_vcpop_m_b32(active, vl) != 0) {
                    vint32m1_t rem = __riscv_vrem_vv_i32m1_m(active, a, b, vl);
                    a = __riscv_vmerge_vvm_i32m1(a, b, active, vl);
                    b = __riscv_vmerge_vvm_i32m1(b, rem, active, vl);
                    vbool32_t bnon0 = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
                    active = __riscv_vmand_mm_b32(mgcd, bnon0, vl);
                }
                vres = __riscv_vmerge_vvm_i32m1(vres, a, mgcd, vl);
            }

            __riscv_vse32_v_i32m1(&dst[r][c], vres, vl);
            c += (int)vl;
        }

        {
            int last = cols - 1;
            int horiz = src[r][last];
            int vert = src[r][last];
            horiz += src[r][last - 1];
            if (r > 0) {
                vert += src[r - 1][last];
            }
            if (r + 1 < rows) {
                vert += src[r + 1][last];
            }

            if (horiz < 0) {
                horiz = -horiz;
            }
            if (vert < 0) {
                vert = -vert;
            }

            if (horiz == 0) {
                dst[r][last] = vert;
            } else if (vert == 0) {
                dst[r][last] = horiz;
            } else {
                int a = horiz;
                int b = vert;
                while (b != 0) {
                    int t = a % b;
                    a = b;
                    b = t;
                }
                dst[r][last] = a;
            }
        }
    }
}
