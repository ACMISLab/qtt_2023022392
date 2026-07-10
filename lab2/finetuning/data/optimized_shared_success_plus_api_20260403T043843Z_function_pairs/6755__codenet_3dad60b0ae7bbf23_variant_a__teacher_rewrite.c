/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6755
 * Dataset record id: teacher::codenet_3dad60b0ae7bbf23_variant_a::grounded_direct_v1
 * sample_id: codenet_3dad60b0ae7bbf23_variant_a
 * split: val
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
long long reduce_with_strided_suppression(const int *data, int n, int step, int gate, int *active, int *accum) {
    long long total = 0;

    if (n <= 0) {
        return 0;
    }
    if (step <= 0) {
        step = 1;
    }

    for (int i = 0; i < n; ++i) {
        if (active[i] && data[i] >= gate) {
            int base = data[i];
            accum[i] += base - gate;
            total += accum[i];

            for (int j = i + step; j < n; j += step) {
                if (!active[j]) {
                    continue;
                }
                if (data[j] < base) {
                    active[j] = 0;
                } else {
                    accum[j] += data[j] - base;
                }
            }
        } else if (active[i]) {
            total += data[i];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_with_strided_suppression(const int *data, int n, int step, int gate, int *active, int *accum)
{
    long long total = 0;

    if (n <= 0) {
        return 0;
    }
    if (step <= 0) {
        step = 1;
    }

    for (int i = 0; i < n; ++i) {
        if (active[i] && data[i] >= gate) {
            int base = data[i];
            accum[i] += base - gate;
            total += accum[i];

            int start = i + step;
            if (start < n) {
                int remaining = (n - 1 - start) / step + 1;
                int done = 0;
                if (step == 1) {
                    while (done < remaining) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(remaining - done));
                        int j0 = start + done;

                        vint32m1_t vact = __riscv_vle32_v_i32m1(active + j0, vl);
                        vbool32_t m_active = __riscv_vmsne_vx_i32m1_b32(vact, 0, vl);

                        if (__riscv_vcpop_m_b32(m_active, vl) != 0) {
                            vint32m1_t vdat = __riscv_vle32_v_i32m1(data + j0, vl);
                            vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vdat, base, vl);
                            vbool32_t m_kill = __riscv_vmand_mm_b32(m_active, m_lt, vl);

                            if (__riscv_vcpop_m_b32(m_kill, vl) != 0) {
                                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                                __riscv_vse32_v_i32m1_m(m_kill, active + j0, vzero, vl);
                            }

                            vbool32_t m_upd = __riscv_vmand_mm_b32(m_active, __riscv_vmnot_m_b32(m_lt, vl), vl);
                            if (__riscv_vcpop_m_b32(m_upd, vl) != 0) {
                                vint32m1_t vacc = __riscv_vle32_v_i32m1(accum + j0, vl);
                                vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vdat, base, vl);
                                vint32m1_t vnew = __riscv_vadd_vv_i32m1(vacc, vdiff, vl);
                                __riscv_vse32_v_i32m1_m(m_upd, accum + j0, vnew, vl);
                            }
                        }

                        done += (int)vl;
                    }
                } else {
                    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

                    while (done < remaining) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(remaining - done));
                        int j0 = start + done * step;

                        vint32m1_t vact = __riscv_vlse32_v_i32m1(active + j0, byte_stride, vl);
                        vbool32_t m_active = __riscv_vmsne_vx_i32m1_b32(vact, 0, vl);

                        if (__riscv_vcpop_m_b32(m_active, vl) != 0) {
                            vint32m1_t vdat = __riscv_vlse32_v_i32m1(data + j0, byte_stride, vl);
                            vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vdat, base, vl);
                            vbool32_t m_kill = __riscv_vmand_mm_b32(m_active, m_lt, vl);

                            if (__riscv_vcpop_m_b32(m_kill, vl) != 0) {
                                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                                __riscv_vsse32_v_i32m1_m(m_kill, active + j0, byte_stride, vzero, vl);
                            }

                            vbool32_t m_upd = __riscv_vmand_mm_b32(m_active, __riscv_vmnot_m_b32(m_lt, vl), vl);
                            if (__riscv_vcpop_m_b32(m_upd, vl) != 0) {
                                vint32m1_t vacc = __riscv_vlse32_v_i32m1(accum + j0, byte_stride, vl);
                                vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vdat, base, vl);
                                vint32m1_t vnew = __riscv_vadd_vv_i32m1(vacc, vdiff, vl);
                                __riscv_vsse32_v_i32m1_m(m_upd, accum + j0, byte_stride, vnew, vl);
                            }
                        }

                        done += (int)vl;
                    }
                }
            }
        } else if (active[i]) {
            total += data[i];
        }
    }

    return total;
}
