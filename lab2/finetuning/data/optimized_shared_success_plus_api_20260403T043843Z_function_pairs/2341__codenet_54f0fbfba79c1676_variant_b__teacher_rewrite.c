/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2341
 * Dataset record id: teacher::codenet_54f0fbfba79c1676_variant_b::grounded_direct_v1
 * sample_id: codenet_54f0fbfba79c1676_variant_b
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
int build_monotone_hull_density(const int *x, const int *y, int n, int *order, int *hull, int hull_capacity, int *density, int rows, int cols) {
    int i, j;
    if (!x || !y || !order || !hull || n <= 0 || hull_capacity <= 0) {
        return 0;
    }
    if (n > hull_capacity / 2) {
        return 0;
    }

    for (i = 0; i < n; ++i) {
        order[i] = i;
    }

    for (i = 1; i < n; ++i) {
        int key = order[i];
        int j2 = i - 1;
        while (j2 >= 0) {
            int a = order[j2];
            if (x[a] < x[key] || (x[a] == x[key] && y[a] <= y[key])) {
                break;
            }
            order[j2 + 1] = order[j2];
            --j2;
        }
        order[j2 + 1] = key;
    }

    int k = 0;
    for (i = 0; i < n; ++i) {
        int p = order[i];
        while (k >= 2) {
            int a = hull[k - 2];
            int b = hull[k - 1];
            long long cross = (long long)(x[b] - x[a]) * (long long)(y[p] - y[a]) -
                              (long long)(y[b] - y[a]) * (long long)(x[p] - x[a]);
            if (cross > 0) {
                break;
            }
            --k;
        }
        hull[k++] = p;
    }

    int t = k + 1;
    for (i = n - 2; i >= 0; --i) {
        int p = order[i];
        while (k >= t) {
            int a = hull[k - 2];
            int b = hull[k - 1];
            long long cross = (long long)(x[b] - x[a]) * (long long)(y[p] - y[a]) -
                              (long long)(y[b] - y[a]) * (long long)(x[p] - x[a]);
            if (cross > 0) {
                break;
            }
            --k;
        }
        hull[k++] = p;
    }

    if (k > 1) {
        --k;
    }
    int hull_count = k;

    if (density && rows > 0 && cols > 0) {
        int total = rows * cols;
        for (i = 0; i < total; ++i) {
            density[i] = 0;
        }

        for (i = 0; i < hull_count; ++i) {
            int p = hull[i];
            int r = y[p];
            int c = x[p];
            int dr, dc;
            for (dr = -1; dr <= 1; ++dr) {
                for (dc = -1; dc <= 1; ++dc) {
                    int rr = r + dr;
                    int cc = c + dc;
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        density[rr * cols + cc] += (dr == 0 && dc == 0) ? 4 : 1;
                    }
                }
            }
        }

        for (i = 0; i < hull_count; ++i) {
            int a = hull[i];
            int b = hull[(i + 1) % hull_count];
            int c0 = x[a], r0 = y[a];
            int c1 = x[b], r1 = y[b];
            int dc = c1 - c0;
            int dr = r1 - r0;
            int step_c = (dc >= 0) ? 1 : -1;
            int step_r = (dr >= 0) ? 1 : -1;

            if (dc < 0) dc = -dc;
            if (dr < 0) dr = -dr;

            if (dc >= dr) {
                int err = dc / 2;
                int cc = c0, rr = r0;
                for (j = 0; j <= dc; ++j) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        density[rr * cols + cc] += 2;
                    }
                    cc += step_c;
                    err -= dr;
                    if (err < 0) {
                        rr += step_r;
                        err += dc;
                    }
                }
            } else {
                int err = dr / 2;
                int cc = c0, rr = r0;
                for (j = 0; j <= dr; ++j) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        density[rr * cols + cc] += 2;
                    }
                    rr += step_r;
                    err -= dc;
                    if (err < 0) {
                        cc += step_c;
                        err += dr;
                    }
                }
            }
        }
    }

    return hull_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_monotone_hull_density(const int *x, const int *y, int n, int *order, int *hull, int hull_capacity, int *density, int rows, int cols)
{
    int i, j;
    if (!x || !y || !order || !hull || n <= 0 || hull_capacity <= 0) {
        return 0;
    }
    if (n > hull_capacity / 2) {
        return 0;
    }

    {
        int idx = 0;
        while (idx < n) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(n - idx));
            vuint32m8_t v = __riscv_vid_v_u32m8(vl);
            v = __riscv_vadd_vx_u32m8(v, (uint32_t)idx, vl);
            __riscv_vse32_v_u32m8((uint32_t *)(order + idx), v, vl);
            idx += (int)vl;
        }
    }

    for (i = 1; i < n; ++i) {
        int key = order[i];
        int j2 = i - 1;
        while (j2 >= 0) {
            int a = order[j2];
            if (x[a] < x[key] || (x[a] == x[key] && y[a] <= y[key])) {
                break;
            }
            order[j2 + 1] = order[j2];
            --j2;
        }
        order[j2 + 1] = key;
    }

    int k = 0;
    for (i = 0; i < n; ++i) {
        int p = order[i];
        while (k >= 2) {
            int a = hull[k - 2];
            int b = hull[k - 1];
            long long cross = (long long)(x[b] - x[a]) * (long long)(y[p] - y[a]) -
                              (long long)(y[b] - y[a]) * (long long)(x[p] - x[a]);
            if (cross > 0) {
                break;
            }
            --k;
        }
        hull[k++] = p;
    }

    int t = k + 1;
    for (i = n - 2; i >= 0; --i) {
        int p = order[i];
        while (k >= t) {
            int a = hull[k - 2];
            int b = hull[k - 1];
            long long cross = (long long)(x[b] - x[a]) * (long long)(y[p] - y[a]) -
                              (long long)(y[b] - y[a]) * (long long)(x[p] - x[a]);
            if (cross > 0) {
                break;
            }
            --k;
        }
        hull[k++] = p;
    }

    if (k > 1) {
        --k;
    }
    int hull_count = k;

    if (density && rows > 0 && cols > 0) {
        int total = rows * cols;
        int idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(total - idx));
            vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8((int32_t *)(density + idx), vz, vl);
            idx += (int)vl;
        }

        for (i = 0; i < hull_count; ++i) {
            int p = hull[i];
            int r = y[p];
            int c = x[p];
            int dr, dc;
            for (dr = -1; dr <= 1; ++dr) {
                for (dc = -1; dc <= 1; ++dc) {
                    int rr = r + dr;
                    int cc = c + dc;
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        density[rr * cols + cc] += (dr == 0 && dc == 0) ? 4 : 1;
                    }
                }
            }
        }

        for (i = 0; i < hull_count; ++i) {
            int a = hull[i];
            int b = hull[(i + 1) % hull_count];
            int c0 = x[a], r0 = y[a];
            int c1 = x[b], r1 = y[b];
            int dc = c1 - c0;
            int dr = r1 - r0;
            int step_c = (dc >= 0) ? 1 : -1;
            int step_r = (dr >= 0) ? 1 : -1;

            if (dc < 0) dc = -dc;
            if (dr < 0) dr = -dr;

            if (dc >= dr) {
                int err = dc / 2;
                int cc = c0, rr = r0;
                for (j = 0; j <= dc; ++j) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        density[rr * cols + cc] += 2;
                    }
                    cc += step_c;
                    err -= dr;
                    if (err < 0) {
                        rr += step_r;
                        err += dc;
                    }
                }
            } else {
                int err = dr / 2;
                int cc = c0, rr = r0;
                for (j = 0; j <= dr; ++j) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        density[rr * cols + cc] += 2;
                    }
                    rr += step_r;
                    err -= dc;
                    if (err < 0) {
                        cc += step_c;
                        err += dr;
                    }
                }
            }
        }
    }

    return hull_count;
}
