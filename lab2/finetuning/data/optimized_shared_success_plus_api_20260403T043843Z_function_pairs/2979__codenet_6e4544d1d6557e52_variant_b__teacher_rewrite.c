/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2979
 * Dataset record id: teacher::codenet_6e4544d1d6557e52_variant_b::grounded_direct_v1
 * sample_id: codenet_6e4544d1d6557e52_variant_b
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
void neighborhood_gcd3x3(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    int i = 0;
    while (i < rows) {
        int j = 0;
        while (j < cols) {
            int g = 0;
            int di = -1;
            while (di <= 1) {
                int ni = i + di;
                if (ni < 0) {
                    ni = 0;
                } else if (ni >= rows) {
                    ni = rows - 1;
                }

                int dj = -1;
                while (dj <= 1) {
                    int nj = j + dj;
                    if (nj < 0) {
                        nj = 0;
                    } else if (nj >= cols) {
                        nj = cols - 1;
                    }

                    int v = src[ni][nj];
                    if (v < 0) {
                        v = -v;
                    }

                    if (g == 0) {
                        g = v;
                    } else {
                        int a = g;
                        int b = v;
                        while (a != 0) {
                            int t = a;
                            a = b % a;
                            b = t;
                        }
                        g = b;
                    }
                    dj++;
                }
                di++;
            }
            dst[i][j] = g;
            j++;
        }
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_gcd3x3(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    if (rows < 3 || cols < 3) {
        int i = 0;
        while (i < rows) {
            int j = 0;
            while (j < cols) {
                int g = 0;
                int di = -1;
                while (di <= 1) {
                    int ni = i + di;
                    if (ni < 0) {
                        ni = 0;
                    } else if (ni >= rows) {
                        ni = rows - 1;
                    }

                    int dj = -1;
                    while (dj <= 1) {
                        int nj = j + dj;
                        if (nj < 0) {
                            nj = 0;
                        } else if (nj >= cols) {
                            nj = cols - 1;
                        }

                        int v = src[ni][nj];
                        if (v < 0) {
                            v = -v;
                        }

                        if (g == 0) {
                            g = v;
                        } else {
                            int a = g;
                            int b = v;
                            while (a != 0) {
                                int t = a;
                                a = b % a;
                                b = t;
                            }
                            g = b;
                        }
                        dj++;
                    }
                    di++;
                }
                dst[i][j] = g;
                j++;
            }
            i++;
        }
        return;
    }

    {
        int j = 0;
        while (j < cols) {
            int g = 0;
            int di = -1;
            while (di <= 1) {
                int ni = di;
                if (ni < 0) {
                    ni = 0;
                } else if (ni >= rows) {
                    ni = rows - 1;
                }

                int dj = -1;
                while (dj <= 1) {
                    int nj = j + dj;
                    if (nj < 0) {
                        nj = 0;
                    } else if (nj >= cols) {
                        nj = cols - 1;
                    }

                    int v = src[ni][nj];
                    if (v < 0) {
                        v = -v;
                    }

                    if (g == 0) {
                        g = v;
                    } else {
                        int a = g;
                        int b = v;
                        while (a != 0) {
                            int t = a;
                            a = b % a;
                            b = t;
                        }
                        g = b;
                    }
                    dj++;
                }
                di++;
            }
            dst[0][j] = g;
            j++;
        }
    }

    int i = 1;
    while (i < rows - 1) {
        {
            int g = 0;
            int di = -1;
            while (di <= 1) {
                int ni = i + di;
                if (ni < 0) {
                    ni = 0;
                } else if (ni >= rows) {
                    ni = rows - 1;
                }

                int dj = -1;
                while (dj <= 1) {
                    int nj = dj;
                    if (nj < 0) {
                        nj = 0;
                    } else if (nj >= cols) {
                        nj = cols - 1;
                    }

                    int v = src[ni][nj];
                    if (v < 0) {
                        v = -v;
                    }

                    if (g == 0) {
                        g = v;
                    } else {
                        int a = g;
                        int b = v;
                        while (a != 0) {
                            int t = a;
                            a = b % a;
                            b = t;
                        }
                        g = b;
                    }
                    dj++;
                }
                di++;
            }
            dst[i][0] = g;
        }

        int j = 1;
        while (j < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - j));

            const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

            vint32m1_t v00 = __riscv_vle32_v_i32m1((const int32_t *)&src[i - 1][j - 1], vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1((const int32_t *)&src[i - 1][j], vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1((const int32_t *)&src[i - 1][j + 1], vl);

            vint32m1_t v10 = __riscv_vle32_v_i32m1((const int32_t *)&src[i][j - 1], vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1((const int32_t *)&src[i][j], vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1((const int32_t *)&src[i][j + 1], vl);

            vint32m1_t v20 = __riscv_vle32_v_i32m1((const int32_t *)&src[i + 1][j - 1], vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1((const int32_t *)&src[i + 1][j], vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1((const int32_t *)&src[i + 1][j + 1], vl);

            {
                vbool32_t m = __riscv_vmslt_vx_i32m1_b32(v00, 0, vl);
                v00 = __riscv_vmerge_vvm_i32m1(v00, __riscv_vneg_v_i32m1(v00, vl), m, vl);
                m = __riscv_vmslt_vx_i32m1_b32(v01, 0, vl);
                v01 = __riscv_vmerge_vvm_i32m1(v01, __riscv_vneg_v_i32m1(v01, vl), m, vl);
                m = __riscv_vmslt_vx_i32m1_b32(v02, 0, vl);
                v02 = __riscv_vmerge_vvm_i32m1(v02, __riscv_vneg_v_i32m1(v02, vl), m, vl);

                m = __riscv_vmslt_vx_i32m1_b32(v10, 0, vl);
                v10 = __riscv_vmerge_vvm_i32m1(v10, __riscv_vneg_v_i32m1(v10, vl), m, vl);
                m = __riscv_vmslt_vx_i32m1_b32(v11, 0, vl);
                v11 = __riscv_vmerge_vvm_i32m1(v11, __riscv_vneg_v_i32m1(v11, vl), m, vl);
                m = __riscv_vmslt_vx_i32m1_b32(v12, 0, vl);
                v12 = __riscv_vmerge_vvm_i32m1(v12, __riscv_vneg_v_i32m1(v12, vl), m, vl);

                m = __riscv_vmslt_vx_i32m1_b32(v20, 0, vl);
                v20 = __riscv_vmerge_vvm_i32m1(v20, __riscv_vneg_v_i32m1(v20, vl), m, vl);
                m = __riscv_vmslt_vx_i32m1_b32(v21, 0, vl);
                v21 = __riscv_vmerge_vvm_i32m1(v21, __riscv_vneg_v_i32m1(v21, vl), m, vl);
                m = __riscv_vmslt_vx_i32m1_b32(v22, 0, vl);
                v22 = __riscv_vmerge_vvm_i32m1(v22, __riscv_vneg_v_i32m1(v22, vl), m, vl);
            }

            vint32m1_t vg = vzero;
            for (int t = 0; t < 9; ++t) {
                vint32m1_t vb;
                switch (t) {
                    case 0: vb = v00; break;
                    case 1: vb = v01; break;
                    case 2: vb = v02; break;
                    case 3: vb = v10; break;
                    case 4: vb = v11; break;
                    case 5: vb = v12; break;
                    case 6: vb = v20; break;
                    case 7: vb = v21; break;
                    default: vb = v22; break;
                }

                vint32m1_t a = vg;
                vint32m1_t b = vb;
                while (1) {
                    vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
                    if (__riscv_vcpop_m_b32(mnz, vl) == 0) {
                        break;
                    }

                    vbool32_t mz = __riscv_vmseq_vx_i32m1_b32(b, 0, vl);
                    vint32m1_t b_safe = __riscv_vmerge_vvm_i32m1(b, vone, mz, vl);
                    vint32m1_t rem = __riscv_vrem_vv_i32m1(a, b_safe, vl);

                    a = __riscv_vmerge_vvm_i32m1(a, b, mnz, vl);
                    b = __riscv_vmerge_vvm_i32m1(b, rem, mnz, vl);
                }
                vg = a;
            }

            __riscv_vse32_v_i32m1((int32_t *)&dst[i][j], vg, vl);

            j += (int)vl;
        }

        {
            int g = 0;
            int di = -1;
            while (di <= 1) {
                int ni = i + di;
                if (ni < 0) {
                    ni = 0;
                } else if (ni >= rows) {
                    ni = rows - 1;
                }

                int dj = -1;
                while (dj <= 1) {
                    int nj = (cols - 1) + dj;
                    if (nj < 0) {
                        nj = 0;
                    } else if (nj >= cols) {
                        nj = cols - 1;
                    }

                    int v = src[ni][nj];
                    if (v < 0) {
                        v = -v;
                    }

                    if (g == 0) {
                        g = v;
                    } else {
                        int a = g;
                        int b = v;
                        while (a != 0) {
                            int t = a;
                            a = b % a;
                            b = t;
                        }
                        g = b;
                    }
                    dj++;
                }
                di++;
            }
            dst[i][cols - 1] = g;
        }

        i++;
    }

    {
        int j = 0;
        while (j < cols) {
            int g = 0;
            int di = -1;
            while (di <= 1) {
                int ni = (rows - 1) + di;
                if (ni < 0) {
                    ni = 0;
                } else if (ni >= rows) {
                    ni = rows - 1;
                }

                int dj = -1;
                while (dj <= 1) {
                    int nj = j + dj;
                    if (nj < 0) {
                        nj = 0;
                    } else if (nj >= cols) {
                        nj = cols - 1;
                    }

                    int v = src[ni][nj];
                    if (v < 0) {
                        v = -v;
                    }

                    if (g == 0) {
                        g = v;
                    } else {
                        int a = g;
                        int b = v;
                        while (a != 0) {
                            int t = a;
                            a = b % a;
                            b = t;
                        }
                        g = b;
                    }
                    dj++;
                }
                di++;
            }
            dst[rows - 1][j] = g;
            j++;
        }
    }
}
