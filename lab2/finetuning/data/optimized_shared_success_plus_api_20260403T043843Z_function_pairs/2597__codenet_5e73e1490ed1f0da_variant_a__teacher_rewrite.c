/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2597
 * Dataset record id: teacher::codenet_5e73e1490ed1f0da_variant_a::grounded_direct_v1
 * sample_id: codenet_5e73e1490ed1f0da_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int assign_stride_sequence_two_tracks(const int *data, int n, int stride, int *track_out) {
    if (n < 0 || stride <= 0 || data == 0) return 0;
    if (n == 0) return 1;
    if (track_out == 0) return 0;

    int saved_last0[n], saved_last1[n];
    unsigned char saved_used0[n], saved_used1[n];
    unsigned char next_choice[n], chosen[n];
    int last0 = 0, last1 = 0;
    unsigned char used0 = 0, used1 = 0;
    int pos = 0;
    next_choice[0] = 0;

    while (pos >= 0) {
        if (pos == n) {
            for (int i = 0; i < n; ++i) {
                track_out[i] = (int)chosen[i];
            }
            return 1;
        }

        if (next_choice[pos] == 0) {
            saved_last0[pos] = last0;
            saved_last1[pos] = last1;
            saved_used0[pos] = used0;
            saved_used1[pos] = used1;
        }

        int cur = data[pos * stride];
        int advanced = 0;
        while (next_choice[pos] < 2) {
            int lane = (int)next_choice[pos];
            next_choice[pos]++;

            if (lane == 0) {
                if (!used0 || last0 <= cur) {
                    chosen[pos] = 0;
                    last0 = cur;
                    used0 = 1;
                    pos++;
                    if (pos < n) next_choice[pos] = 0;
                    advanced = 1;
                    break;
                }
            } else {
                if (!used1 || last1 <= cur) {
                    chosen[pos] = 1;
                    last1 = cur;
                    used1 = 1;
                    pos++;
                    if (pos < n) next_choice[pos] = 0;
                    advanced = 1;
                    break;
                }
            }
        }

        if (advanced) continue;

        pos--;
        if (pos < 0) break;
        last0 = saved_last0[pos];
        last1 = saved_last1[pos];
        used0 = saved_used0[pos];
        used1 = saved_used1[pos];
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int assign_stride_sequence_two_tracks(const int *data, int n, int stride, int *track_out)
{
    if (n < 0 || stride <= 0 || data == 0) return 0;
    if (n == 0) return 1;
    if (track_out == 0) return 0;

    int32_t values[n];
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vint32m4_t vs = __riscv_vlse32_v_i32m4((const int32_t *)data + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
        __riscv_vse32_v_i32m4(values + i, vs, vl);
        i += (int)vl;
    }

    int saved_last0[n], saved_last1[n];
    unsigned char saved_used0[n], saved_used1[n];
    unsigned char next_choice[n];
    int32_t chosen[n];

    int last0 = 0, last1 = 0;
    unsigned char used0 = 0, used1 = 0;
    int pos = 0;
    next_choice[0] = 0;

    while (pos >= 0) {
        if (pos == n) {
            for (int i = 0; i < n; ) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
                vint32m4_t vc = __riscv_vle32_v_i32m4(chosen + i, vl);
                __riscv_vse32_v_i32m4((int32_t *)track_out + i, vc, vl);
                i += (int)vl;
            }
            return 1;
        }

        if (next_choice[pos] == 0) {
            saved_last0[pos] = last0;
            saved_last1[pos] = last1;
            saved_used0[pos] = used0;
            saved_used1[pos] = used1;
        }

        int cur = values[pos];
        int advanced = 0;
        while (next_choice[pos] < 2) {
            int lane = (int)next_choice[pos];
            next_choice[pos]++;

            if (lane == 0) {
                if (!used0 || last0 <= cur) {
                    chosen[pos] = 0;
                    last0 = cur;
                    used0 = 1;
                    pos++;
                    if (pos < n) next_choice[pos] = 0;
                    advanced = 1;
                    break;
                }
            } else {
                if (!used1 || last1 <= cur) {
                    chosen[pos] = 1;
                    last1 = cur;
                    used1 = 1;
                    pos++;
                    if (pos < n) next_choice[pos] = 0;
                    advanced = 1;
                    break;
                }
            }
        }

        if (advanced) continue;

        pos--;
        if (pos < 0) break;
        last0 = saved_last0[pos];
        last1 = saved_last1[pos];
        used0 = saved_used0[pos];
        used1 = saved_used1[pos];
    }

    return 0;
}
