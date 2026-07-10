/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7038
 * Dataset record id: teacher::codenet_b5a37808c372f391_variant_b::grounded_direct_v1
 * sample_id: codenet_b5a37808c372f391_variant_b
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
int prime_neighborhood_accumulate(const int *grid, int rows, int cols, int max_value, unsigned char *composite, int *out) {
    if (!grid || !composite || !out || rows <= 0 || cols <= 0 || max_value < 0) {
        return 0;
    }

    for (int i = 0; i <= max_value; ++i) {
        composite[i] = 0;
    }
    if (max_value >= 0) composite[0] = 1;
    if (max_value >= 1) composite[1] = 1;

    for (int i = 2; (long long)i * (long long)i <= max_value; ++i) {
        if (composite[i]) {
            continue;
        }
        for (int j = i * i; j <= max_value; j += i) {
            composite[j] = 1;
        }
    }

    int prime_hits = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                const int *row_ptr = grid + nr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    int v = row_ptr[nc];
                    if (v >= 2 && v <= max_value && !composite[v]) {
                        sum += v;
                        ++prime_hits;
                    }
                }
            }
            out[r * cols + c] = sum;
        }
    }

    return prime_hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_neighborhood_accumulate(const int *grid, int rows, int cols, int max_value, unsigned char *composite, int *out)
{
    if (!grid || !composite || !out || rows <= 0 || cols <= 0 || max_value < 0) {
        return 0;
    }

    for (int i = 0; i <= max_value; ++i) {
        composite[i] = 0;
    }
    if (max_value >= 0) composite[0] = 1;
    if (max_value >= 1) composite[1] = 1;

    for (int i = 2; (long long)i * (long long)i <= max_value; ++i) {
        if (composite[i]) continue;
        for (int j = i * i; j <= max_value; j += i) {
            composite[j] = 1;
        }
    }

    int pv0[cols], pv1[cols], pv2[cols];
    int pi0[cols], pi1[cols], pi2[cols];

    int *pv_prev = pv0, *pv_cur = pv1, *pv_next = pv2;
    int *pi_prev = pi0, *pi_cur = pi1, *pi_next = pi2;

    for (int c = 0; c < cols; ++c) {
        pv_prev[c] = 0;
        pi_prev[c] = 0;
    }

    {
        int ridx = 0;
        for (int c = 0; c < cols; ++c) {
            int v = grid[ridx * cols + c];
            if (v >= 2 && v <= max_value && !composite[v]) {
                pv_cur[c] = v;
                pi_cur[c] = 1;
            } else {
                pv_cur[c] = 0;
                pi_cur[c] = 0;
            }
        }
    }

    if (rows > 1) {
        int ridx = 1;
        for (int c = 0; c < cols; ++c) {
            int v = grid[ridx * cols + c];
            if (v >= 2 && v <= max_value && !composite[v]) {
                pv_next[c] = v;
                pi_next[c] = 1;
            } else {
                pv_next[c] = 0;
                pi_next[c] = 0;
            }
        }
    } else {
        for (int c = 0; c < cols; ++c) {
            pv_next[c] = 0;
            pi_next[c] = 0;
        }
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vhit_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
    int prime_hits_scalar = 0;

    for (int r = 0; r < rows; ++r) {
        int *out_row = out + r * cols;

        {
            int sum0 = pv_prev[0] + pv_cur[0] + pv_next[0];
            int hit0 = pi_prev[0] + pi_cur[0] + pi_next[0];
            if (cols > 1) {
                sum0 += pv_prev[1] + pv_cur[1] + pv_next[1];
                hit0 += pi_prev[1] + pi_cur[1] + pi_next[1];
            }
            out_row[0] = sum0;
            prime_hits_scalar += hit0;
        }

        if (cols > 2) {
            for (int c = 1; c < cols - 1; c += (int)vlmax) {
                int remaining = (cols - 1) - c;
                size_t cur = (remaining < (int)vlmax) ? (size_t)remaining : vlmax;
                vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)cur, vlmax);

                vint32m1_t pp_l = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(pv_prev + c - 1), vlmax);
                vint32m1_t pp_m = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(pv_prev + c), vlmax);
                vint32m1_t pp_r = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(pv_prev + c + 1), vlmax);
                vint32m1_t pp_s = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(pp_l, pp_m, vlmax), pp_r, vlmax);

                vint32m1_t pc_l = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(pv_cur + c - 1), vlmax);
                vint32m1_t pc_m = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(pv_cur + c), vlmax);
                vint32m1_t pc_r = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(pv_cur + c + 1), vlmax);
                vint32m1_t pc_s = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(pc_l, pc_m, vlmax), pc_r, vlmax);

                vint32m1_t pn_l = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(pv_next + c - 1), vlmax);
                vint32m1_t pn_m = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(pv_next + c), vlmax);
                vint32m1_t pn_r = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(pv_next + c + 1), vlmax);
                vint32m1_t pn_s = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(pn_l, pn_m, vlmax), pn_r, vlmax);

                vint32m1_t total_sum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(pp_s, pc_s, vlmax), pn_s, vlmax);
                __riscv_vse32_v_i32m1_m(m, (int32_t *)(out_row + c), total_sum, vlmax);

                vint32m1_t ip_l = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(pi_prev + c - 1), vlmax);
                vint32m1_t ip_m = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(pi_prev + c), vlmax);
                vint32m1_t ip_r = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(pi_prev + c + 1), vlmax);
                vint32m1_t ip_s = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(ip_l, ip_m, vlmax), ip_r, vlmax);

                vint32m1_t ic_l = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(pi_cur + c - 1), vlmax);
                vint32m1_t ic_m = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(pi_cur + c), vlmax);
                vint32m1_t ic_r = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(pi_cur + c + 1), vlmax);
                vint32m1_t ic_s = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(ic_l, ic_m, vlmax), ic_r, vlmax);

                vint32m1_t in_l = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(pi_next + c - 1), vlmax);
                vint32m1_t in_m = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(pi_next + c), vlmax);
                vint32m1_t in_r = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(pi_next + c + 1), vlmax);
                vint32m1_t in_s = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(in_l, in_m, vlmax), in_r, vlmax);

                vint32m1_t total_hit = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(ip_s, ic_s, vlmax), in_s, vlmax);
                vhit_acc = __riscv_vadd_vv_i32m1_m(m, vhit_acc, total_hit, vlmax);
            }
        }

        if (cols > 1) {
            int last = cols - 1;
            int sum1 = pv_prev[last] + pv_cur[last] + pv_next[last]
                     + pv_prev[last - 1] + pv_cur[last - 1] + pv_next[last - 1];
            int hit1 = pi_prev[last] + pi_cur[last] + pi_next[last]
                     + pi_prev[last - 1] + pi_cur[last - 1] + pi_next[last - 1];
            out_row[last] = sum1;
            prime_hits_scalar += hit1;
        }

        int *tpv = pv_prev;
        pv_prev = pv_cur;
        pv_cur = pv_next;
        pv_next = tpv;

        int *tpi = pi_prev;
        pi_prev = pi_cur;
        pi_cur = pi_next;
        pi_next = tpi;

        int new_r = r + 2;
        if (new_r < rows) {
            for (int c = 0; c < cols; ++c) {
                int v = grid[new_r * cols + c];
                if (v >= 2 && v <= max_value && !composite[v]) {
                    pv_next[c] = v;
                    pi_next[c] = 1;
                } else {
                    pv_next[c] = 0;
                    pi_next[c] = 0;
                }
            }
        } else {
            for (int c = 0; c < cols; ++c) {
                pv_next[c] = 0;
                pi_next[c] = 0;
            }
        }
    }

    const vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vhit_acc, z, vlmax);
    const int prime_hits_vec = __riscv_vmv_x_s_i32m1_i32(red);
    return prime_hits_scalar + prime_hits_vec;
}
