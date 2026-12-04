(******************************************************************************
 *                                  OxCaml                                    *
 * -------------------------------------------------------------------------- *
 *                               MIT License                                  *
 *                                                                            *
 * Copyright (c) 2026 Jane Street Group LLC                                   *
 * opensource-contacts@janestreet.com                                         *
 *                                                                            *
 * Permission is hereby granted, free of charge, to any person obtaining a    *
 * copy of this software and associated documentation files (the "Software"), *
 * to deal in the Software without restriction, including without limitation  *
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,   *
 * and/or sell copies of the Software, and to permit persons to whom the      *
 * Software is furnished to do so, subject to the following conditions:       *
 *                                                                            *
 * The above copyright notice and this permission notice shall be included    *
 * in all copies or substantial portions of the Software.                     *
 *                                                                            *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR *
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,   *
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL    *
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER *
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING    *
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER        *
 * DEALINGS IN THE SOFTWARE.                                                  *
 ******************************************************************************)

(* The statements of the rebuild on the machine of regions
   (FlambdaReaperRegionsSpec.v, FlambdaReaperRegionsCcSpec.v,
   FlambdaReaperRegionsUnboxSpec.v, FlambdaReaperRegionsFixedSpec.v) that
   take a least solution, for the tables of the compiler's schedule
   (FlambdaReaperScheduleSpec.schedule_solution) in its place.

   This file is to be reviewed: the statements, each a copy of the
   statement of the file named before it, of its name with [schedule_]
   in place of [least_], with [schedule_solution] in place of
   [least_solution] and the other premises kept. The proofs are
   FlambdaReaperRegionsScheduleProofs.v, which needs no review.

   What the proofs read of the least solution: that it is closed, the
   checks of the solution that the statements of the rebuild ask
   ([check_field_used_exact], [check_apply_widgets],
   [check_unboxed_reads]), which hold of the tables of the schedule
   (FlambdaReaperScheduleSpec.v), and two facts of its derivations: no
   tuple is an alias from the node of all the constants, nor a local
   field read into it (the graph of the traversal has no fact that puts
   anything there), and no usage of that node is that of another node.
   The rules derive these whatever the guards, so the tuples of the
   schedule, each of which the rules derive with no guard false
   (FlambdaReaperScheduleSpec.schedule_derivable_statement), have them.
   Nothing is found false. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaReaperScheduleSpec.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaPrimitiveModel
  FlambdaModel FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaNameAbstractionSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperCallingConventionsSpec
  FlambdaReaperUnboxing FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperLeastSpec
  FlambdaReaperLocalFields FlambdaRegionsSpec FlambdaRegionsErasureSpec
  FlambdaRegionsCheckSpec FlambdaReaperRegionsSpec FlambdaReaperRegionsCcSpec
  FlambdaReaperRegionsUnboxSpec FlambdaReaperRegionsFixedSpec.
Import ListNotations.

(* FlambdaReaperRegionsSpec.v. *)

Definition schedule_rebuild_regions_refines_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (preserve_direct_calls : bool) (cert : certificate) (base : symbol),
    regions_plain [] e = true ->
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free (erase [] e) = true ->
    in_flow_fragment (erase [] e) = true ->
    any_kind_arguments (erase [] e) = true ->
    results_kinded [] [] (erase [] e) = true ->
    well_formed_unit u (erase [] e) = true ->
    exits_one_value u (erase [] e) = true ->
    schedule_solution is_local (traverse_unit flag u e) T ->
    region_names_fresh base e empty_static_env = true ->
    erasable e empty_static_env = true ->
    region_names_fresh base
      (rebuild_unit_from_tables (traverse_unit flag u e) T
         preserve_direct_calls e)
      empty_static_env
    = true ->
    erasable
      (rebuild_unit_from_tables (traverse_unit flag u e) T
         preserve_direct_calls e)
      empty_static_env
    = true ->
    region_check cert empty_static_env
      (rebuild_unit_from_tables (traverse_unit flag u e) T
         preserve_direct_calls e)
    = true ->
    regions_refine_observably empty_static_env base e
      (rebuild_unit_from_tables (traverse_unit flag u e) T
         preserve_direct_calls e).

Definition schedule_rebuild_regions_refines_checked_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (preserve_direct_calls : bool) (cert : certificate) (base : symbol),
    regions_plain [] e = true ->
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free (erase [] e) = true ->
    in_flow_fragment (erase [] e) = true ->
    any_kind_arguments (erase [] e) = true ->
    results_kinded [] [] (erase [] e) = true ->
    well_formed_unit u (erase [] e) = true ->
    exits_one_value u (erase [] e) = true ->
    schedule_solution is_local (traverse_unit flag u e) T ->
    region_names_fresh base e empty_static_env = true ->
    erasable e empty_static_env = true ->
    region_check cert empty_static_env
      (rebuild_unit_from_tables (traverse_unit flag u e) T
         preserve_direct_calls e)
    = true ->
    regions_refine_observably empty_static_env base e
      (rebuild_unit_from_tables (traverse_unit flag u e) T
         preserve_direct_calls e).

(* FlambdaReaperRegionsCcSpec.v. *)

Definition schedule_rebuild_cc_regions_refines_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (preserve_direct_calls : bool) (cert : certificate) (base : symbol),
    regions_cc_plain e = true ->
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free (erase [] e) = true ->
    in_flow_fragment (erase [] e) = true ->
    any_kind_arguments (erase [] e) = true ->
    results_kinded [] [] (erase [] e) = true ->
    well_formed_unit u (erase [] e) = true ->
    exits_one_value u (erase [] e) = true ->
    schedule_solution is_local (traverse_unit flag u e) T ->
    check_widgets_read_only (traverse_unit flag u e) = true ->
    region_names_fresh base e empty_static_env = true ->
    erasable e empty_static_env = true ->
    region_check cert empty_static_env
      (rebuild_unit_cc_from_tables (traverse_unit flag u e) T
         (derive_cannot_change (traverse_unit flag u e) T)
         (unit_code_deps flag u e) preserve_direct_calls e)
    = true ->
    regions_refine_observably empty_static_env base e
      (rebuild_unit_cc_from_tables (traverse_unit flag u e) T
         (derive_cannot_change (traverse_unit flag u e) T)
         (unit_code_deps flag u e) preserve_direct_calls e).

Definition schedule_rebuild_cc_auto_regions_refines_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (preserve_direct_calls : bool) (cert : certificate) (base : symbol),
    regions_cc_plain e = true ->
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free (erase [] e) = true ->
    in_flow_fragment (erase [] e) = true ->
    any_kind_arguments (erase [] e) = true ->
    results_kinded [] [] (erase [] e) = true ->
    well_formed_unit u (erase [] e) = true ->
    exits_one_value u (erase [] e) = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    region_names_fresh base e empty_static_env = true ->
    erasable e empty_static_env = true ->
    region_check cert empty_static_env
      (rebuild_unit_cc_from_tables (traverse_unit Auto u e) T
         (derive_cannot_change (traverse_unit Auto u e) T)
         (unit_code_deps Auto u e) preserve_direct_calls e)
    = true ->
    regions_refine_observably empty_static_env base e
      (rebuild_unit_cc_from_tables (traverse_unit Auto u e) T
         (derive_cannot_change (traverse_unit Auto u e) T)
         (unit_code_deps Auto u e) preserve_direct_calls e).

(* FlambdaReaperRegionsUnboxSpec.v. *)

Definition schedule_rebuild_unbox_regions_refines_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (max_unbox_size : nat)
    (lambda_lifting preserve_direct_calls : bool) (cert : certificate)
    (base : symbol),
    regions_plain [] e = true ->
    is_local_slots_only is_local ->
    in_flow_fragment (erase [] e) = true ->
    static_constants (unit_codes (erase [] e)) (erase [] e) = true ->
    results_kinded [] [] (erase [] e) = true ->
    well_formed_unit u (erase [] e) = true ->
    exits_one_value u (erase [] e) = true ->
    schedule_solution is_local (traverse_unit flag u e) T ->
    local_unboxing (traverse_unit flag u (erase [] e)) T (derive_dominated T)
      (least_to_unbox is_local (traverse_unit flag u e) T max_unbox_size
         lambda_lifting)
      (erase [] e)
    = true ->
    check_reads_read_only is_local (traverse_unit flag u e)
      (derive_dominated T)
      (least_to_unbox is_local (traverse_unit flag u e) T max_unbox_size
         lambda_lifting)
    = true ->
    region_names_fresh base e empty_static_env = true ->
    erasable e empty_static_env = true ->
    region_check cert empty_static_env
      (rebuild_unit_unbox (traverse_unit flag u e) T
         (derive_cannot_change (traverse_unit flag u e) T)
         (unit_code_deps flag u e) (derive_dominated T)
         (least_to_unbox is_local (traverse_unit flag u e) T max_unbox_size
            lambda_lifting)
         preserve_direct_calls e)
    = true ->
    regions_refine_observably empty_static_env base e
      (rebuild_unit_unbox (traverse_unit flag u e) T
         (derive_cannot_change (traverse_unit flag u e) T)
         (unit_code_deps flag u e) (derive_dominated T)
         (least_to_unbox is_local (traverse_unit flag u e) T max_unbox_size
            lambda_lifting)
         preserve_direct_calls e).

(* FlambdaReaperRegionsFixedSpec.v. *)

Definition schedule_rebuild_unbox_fixed_regions_refines_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (max_unbox_size : nat)
    (lambda_lifting preserve_direct_calls : bool) (cert : certificate)
    (base : symbol),
    regions_local e = true ->
    fresh_name (names_of (erase [] e)) = fresh_name (names_of e) ->
    is_local_slots_only is_local ->
    in_flow_fragment (erase [] e) = true ->
    any_kind_arguments (erase [] e) = true ->
    results_kinded [] [] (erase [] e) = true ->
    well_formed_unit u (erase [] e) = true ->
    exits_one_value u (erase [] e) = true ->
    schedule_solution is_local (traverse_unit flag u e) T ->
    check_closed is_local (traverse_unit flag u (erase [] e)) (alias_consts T)
    = true ->
    check_local_reads_used is_local (traverse_unit flag u (erase [] e))
      (alias_consts T)
    = true ->
    check_field_used_exact is_local (traverse_unit flag u (erase [] e))
      (alias_consts T)
    = true ->
    check_cc_closed (traverse_unit flag u (erase [] e)) (alias_consts T)
      (derive_cannot_change (traverse_unit flag u e) T)
    = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u (erase [] e)) (alias_consts T)
    = true ->
    calls_unboxing (traverse_unit flag u (erase [] e)) (alias_consts T)
      (derive_cannot_change (traverse_unit flag u e) T)
      (unit_code_deps flag u (erase [] e)) (derive_dominated T)
      (least_to_unbox is_local (traverse_unit flag u e) T max_unbox_size
         lambda_lifting)
      (erase [] e)
    = true ->
    check_unboxed_reads (traverse_unit flag u (erase [] e)) (alias_consts T)
      (derive_dominated T)
      (least_to_unbox is_local (traverse_unit flag u e) T max_unbox_size
         lambda_lifting)
    = true ->
    region_names_fresh base e empty_static_env = true ->
    erasable e empty_static_env = true ->
    region_check cert empty_static_env
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T
         (derive_cannot_change (traverse_unit flag u e) T)
         (unit_code_deps flag u e) (derive_dominated T)
         (least_to_unbox is_local (traverse_unit flag u e) T max_unbox_size
            lambda_lifting)
         preserve_direct_calls e)
    = true ->
    regions_refine_observably empty_static_env base e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T
         (derive_cannot_change (traverse_unit flag u e) T)
         (unit_code_deps flag u e) (derive_dominated T)
         (least_to_unbox is_local (traverse_unit flag u e) T max_unbox_size
            lambda_lifting)
         preserve_direct_calls e).
