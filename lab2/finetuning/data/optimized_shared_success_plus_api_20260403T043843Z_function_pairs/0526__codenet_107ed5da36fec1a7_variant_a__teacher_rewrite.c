/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0526
 * Dataset record id: teacher::codenet_107ed5da36fec1a7_variant_a::grounded_direct_v1
 * sample_id: codenet_107ed5da36fec1a7_variant_a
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
int stride_conditional_reduce(const int *data, int n, int step, int target, int *mask) {
    if (data == 0 || mask == 0 || n <= 0 || step <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = 0;
    }

    int best_sum = 0;
    int best_gap = 0x7fffffff;
    int best_offset = 0;
    int best_end = -1;

    for (int offset = 0; offset < step && offset < n; ++offset) {
        int running = 0;
        for (int i = offset; i < n; i += step) {
            int v = *(data + i);
            if (v >= 0 || running + v >= 0) {
                running += v;
            }

            int gap = running - target;
            if (gap < 0) {
                gap = -gap;
            }

            if (gap < best_gap) {
                best_gap = gap;
                best_sum = running;
                best_offset = offset;
                best_end = i;
            }
        }
    }

    if (best_end >= 0) {
        int running = 0;
        for (int i = best_offset; i <= best_end; i += step) {
            int v = data[i];
            if (v >= 0 || running + v >= 0) {
                running += v;
                mask[i] = 1;
            }
        }
    }

    return best_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>
#include <limits.h>

int stride_conditional_reduce(const int *data, int n, int step, int target, int *mask)
{
    if (data == 0 || mask == 0 || n <= 0 || step <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        __riscv_vse32_v_i32m1((int32_t *)(mask + i), __riscv_vmv_v_x_i32m1(0, vl), vl);
        i += (int)vl;
    }

    int best_sum = 0;
    int best_gap = INT_MAX;
    long long best_key = 0x7fffffffffffffffLL;
    int best_offset = 0;
    int best_end = -1;

    int offsets = step < n ? step : n;
    long long n1 = (long long)n + 1;

    if (offsets == 1) {
        int running = 0;
        for (int i = 0; i < n; i += step) {
            int v = data[i];
            if (v >= 0 || running + v >= 0) {
                running += v;
            }

            int gap = running - target;
            if (gap < 0) {
                gap = -gap;
            }

            if (gap < best_gap) {
                best_gap = gap;
                best_sum = running;
                best_offset = 0;
                best_end = i;
                best_key = (long long)i;
            }
        }
    } else {
        for (int off0 = 0; off0 < offsets; ) {
            size_t vl0 = __riscv_vsetvl_e32m1((size_t)(offsets - off0));
            vint32m1_t vrunning = __riscv_vmv_v_x_i32m1(0, vl0);

            for (int j = 0; ; ++j) {
                int base = off0 + j * step;
                if (base >= n) {
                    break;
                }

                int active = n - base;
                if (active <= 0) {
                    break;
                }
                if (active > (int)vl0) {
                    active = (int)vl0;
                }

                size_t vl = __riscv_vsetvl_e32m1((size_t)active);

                vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(data + base), vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vrunning, vx, vl);

                vbool32_t mpos = __riscv_vmsge_vx_i32m1_b32(vx, 0, vl);
                vbool32_t msumge0 = __riscv_vmsge_vx_i32m1_b32(vsum, 0, vl);
                vbool32_t mcond = __riscv_vmor_mm_b32(mpos, msumge0, vl);

                vrunning = __riscv_vmerge_vvm_i32m1(vrunning, vsum, mcond, vl);

                vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vrunning, target, vl);
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vl);
                vint32m1_t vgap = __riscv_vmerge_vvm_i32m1(vdiff, vneg, mneg, vl);

                vint32m1_t vinit = __riscv_vmv_v_x_i32m1(INT_MAX, vl);
                vint32m1_t vmin = __riscv_vredmin_vs_i32m1_i32m1(vgap, vinit, vl);
                int min_gap = __riscv_vmv_x_s_i32m1_i32(vmin);

                vbool32_t mmeq = __riscv_vmseq_vx_i32m1_b32(vgap, min_gap, vl);
                long first = __riscv_vfirst_m_b32(mmeq, vl);
                if (first >= 0) {
                    int lane = (int)first;
                    int offset = off0 + lane;
                    int idx = offset + j * step;
                    long long key = (long long)offset * n1 + (long long)idx;

                    if (min_gap < best_gap || (min_gap == best_gap && key < best_key)) {
                        vint32m1_t vsel = __riscv_vslidedown_vx_i32m1(vrunning, (size_t)lane, vl);
                        int running_sel = __riscv_vmv_x_s_i32m1_i32(vsel);

                        best_gap = min_gap;
                        best_key = key;
                        best_sum = running_sel;
                        best_offset = offset;
                        best_end = idx;
                    }
                }
            }

            off0 += (int)vl0;
        }
    }

    if (best_end >= 0) {
        int running = 0;
        for (int i = best_offset; i <= best_end; i += step) {
            int v = data[i];
            if (v >= 0 || running + v >= 0) {
                running += v;
                mask[i] = 1;
            }
        }
    }

    return best_sum;
}
