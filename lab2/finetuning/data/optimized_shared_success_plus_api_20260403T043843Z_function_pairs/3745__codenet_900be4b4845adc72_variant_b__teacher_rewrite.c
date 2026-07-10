/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3745
 * Dataset record id: teacher::codenet_900be4b4845adc72_variant_b::grounded_direct_v1
 * sample_id: codenet_900be4b4845adc72_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int build_queen_pressure_map(const int *board, int n, int *pressure) {
    if (n <= 0) {
        return 0;
    }

    int diag_len = 2 * n - 1;
    int row_count[n];
    int col_count[n];
    int diag_main[diag_len];
    int diag_anti[diag_len];
    int base[n * n];

    for (int i = 0; i < n; ++i) {
        row_count[i] = 0;
        col_count[i] = 0;
    }
    for (int i = 0; i < diag_len; ++i) {
        diag_main[i] = 0;
        diag_anti[i] = 0;
    }

    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            int idx = r * n + c;
            if (board[idx] != 0) {
                row_count[r] += 1;
                col_count[c] += 1;
                diag_main[r - c + n - 1] += 1;
                diag_anti[r + c] += 1;
            }
        }
    }

    int occupied_conflict_sum = 0;
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            int idx = r * n + c;
            int v = row_count[r] + col_count[c] + diag_main[r - c + n - 1] + diag_anti[r + c];
            if (board[idx] != 0) {
                v -= 4;
                occupied_conflict_sum += v;
            }
            base[idx] = v;
        }
    }

    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= n) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= n) {
                        continue;
                    }
                    sum += base[nr * n + nc];
                }
            }
            pressure[r * n + c] = sum;
        }
    }

    return occupied_conflict_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_queen_pressure_map(const int *board, int n, int *pressure)
{
    if (n <= 0) {
        return 0;
    }

    int diag_len = 2 * n - 1;
    int row_count[n];
    int col_count[n];
    int diag_main[diag_len];
    int diag_anti[diag_len];
    int base[n * n];

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(row_count + i), vz, vl);
        __riscv_vse32_v_i32m1((int32_t *)(col_count + i), vz, vl);
        i += (int)vl;
    }
    for (int i = 0; i < diag_len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(diag_len - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(diag_main + i), vz, vl);
        __riscv_vse32_v_i32m1((int32_t *)(diag_anti + i), vz, vl);
        i += (int)vl;
    }

    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            int idx = r * n + c;
            if (board[idx] != 0) {
                row_count[r] += 1;
                col_count[c] += 1;
                diag_main[r - c + n - 1] += 1;
                diag_anti[r + c] += 1;
            }
        }
    }

    ptrdiff_t dstride = -(ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvlmax_e32m4();
    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);

    for (int r = 0; r < n; ++r) {
        int row_off = r * n;
        int rowv = row_count[r];
        for (int c = 0; c < n; ) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(n - c));

            vint32m4_t vcol = __riscv_vle32_v_i32m4((const int32_t *)(col_count + c), vl);
            vint32m4_t vanti = __riscv_vle32_v_i32m4((const int32_t *)(diag_anti + r + c), vl);
            vint32m4_t vmain = __riscv_vlse32_v_i32m4((const int32_t *)(diag_main + (r + n - 1 - c)), dstride, vl);

            vint32m4_t v = __riscv_vadd_vv_i32m4(vcol, vanti, vl);
            v = __riscv_vadd_vv_i32m4(v, vmain, vl);
            v = __riscv_vadd_vx_i32m4(v, rowv, vl);

            vint32m4_t vb = __riscv_vle32_v_i32m4((const int32_t *)(board + row_off + c), vl);
            vbool8_t mocc = __riscv_vmsne_vx_i32m4_b8(vb, 0, vl);

            v = __riscv_vadd_vx_i32m4_m(mocc, v, -4, vl);
            __riscv_vse32_v_i32m4((int32_t *)(base + row_off + c), v, vl);
            vacc = __riscv_vadd_vv_i32m4_m(mocc, vacc, v, vl);

            c += (int)vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m4_i32m1(vacc, vzero, vlmax);
    int occupied_conflict_sum = __riscv_vmv_x_s_i32m1_i32(vred);

    int vertical[n];
    for (int r = 0; r < n; ++r) {
        int row_off = r * n;

        for (int c = 0; c < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - c));
            vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(base + row_off + c), vl);
            if (r > 0) {
                vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(base + (r - 1) * n + c), vl);
                vcur = __riscv_vadd_vv_i32m1(vcur, vup, vl);
            }
            if (r + 1 < n) {
                vint32m1_t vdn = __riscv_vle32_v_i32m1((const int32_t *)(base + (r + 1) * n + c), vl);
                vcur = __riscv_vadd_vv_i32m1(vcur, vdn, vl);
            }
            __riscv_vse32_v_i32m1((int32_t *)(vertical + c), vcur, vl);
            c += (int)vl;
        }

        if (n == 1) {
            pressure[row_off] = vertical[0];
            continue;
        }

        pressure[row_off] = vertical[0] + vertical[1];

        for (int c = 1; c < n - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((n - 1) - c));
            vint32m1_t vlft = __riscv_vle32_v_i32m1((const int32_t *)(vertical + c - 1), vl);
            vint32m1_t vmid = __riscv_vle32_v_i32m1((const int32_t *)(vertical + c), vl);
            vint32m1_t vrgt = __riscv_vle32_v_i32m1((const int32_t *)(vertical + c + 1), vl);
            vint32m1_t vs = __riscv_vadd_vv_i32m1(vlft, vmid, vl);
            vs = __riscv_vadd_vv_i32m1(vs, vrgt, vl);
            __riscv_vse32_v_i32m1((int32_t *)(pressure + row_off + c), vs, vl);
            c += (int)vl;
        }

        pressure[row_off + n - 1] = vertical[n - 2] + vertical[n - 1];
    }

    return occupied_conflict_sum;
}
