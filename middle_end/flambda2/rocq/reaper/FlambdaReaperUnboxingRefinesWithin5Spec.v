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


(* The relation between the traversal of a unit of the plain class of
   FlambdaReaperUnboxingRefinesWithin4Spec.v and that of its first
   rebuild, through the whole unit, and [analysis_within] for the units
   of the class whose first rebuild gives no argument poison.

   This file is to be reviewed: the definitions ([calls_ok],
   [unit_calls_ok], [args_kept], [constructor_sites_met]), the statements
   and the examples. The proofs are in
   FlambdaReaperUnboxingRefinesWithin5SimProofs.v,
   FlambdaReaperUnboxingRefinesWithin5PoisonProofs.v and
   FlambdaReaperUnboxingRefinesWithin5Proofs.v, which need no review.

   [plain_within_statement]: for every unit of the class
   ([plain_unit], [plain_rebuild]) whose tables are closed, with every
   code of the unit in [cannot_change], a renaming [r] that renames only
   made nodes ([renaming_ok]) takes the facts of the first rebuilt unit
   within the unit's up to poison ([facts_within_poison]). The renaming
   is that of the two runs of the traversal: each node that the
   traversal of the first rebuilt unit makes goes to the node that the
   traversal of the unit makes at the same place, the traversal of the
   unit making more nodes where the rebuild drops a term (a [Let], a
   handler whose continuation the rebuilt body does not apply, a term
   made [Invalid]) or deletes code (whose code dep the first rebuilt unit
   does not prepare). The facts of the first rebuilt unit that are not
   the unit's, renamed, are those with poison in place of a node: an
   alias, a use or an [any_usage] of a node with no use, a field of a
   block from a node or of a field with no use, an argument. The closed
   tables give no use to the readers of a node with no use, so that the
   unit's tables with poison have the alias to the constants and the
   [any_source] that such a fact asks.

   With [within_poison_analysis_within_statement] of
   FlambdaReaperUnboxingRefinesWithin4Spec.v, a unit of the class passes
   [analysis_within] with this renaming wherever [unit_poison_ok] and
   [poison_sites_met] hold of its tables. The solution's side, in the
   least tables ([least_solution]) with no local field:
   - [plain_constructor_sites_statement]: the fields given poison meet
     [poison_constructor_ok] ([constructor_sites_met], the half of
     [poison_sites_met] on fields). A field is given poison where its node
     or the field has no use; the readers of the field then have no use:
     through the uses of the block by the rules, and through its sources
     by the uses that the least tables derive back along the aliases that
     give the sources.
   - [plain_unit_poison_statement]: [unit_poison_ok] holds where the
     constants have any usage and the flag is not [Auto] (no alias on any
     source): a call of an argument has a use (the node that reads its code
     id has any usage), a node that holds a field has a source (a block
     holds [Is_int] of the constants, a closure a function slot, a call
     witness its code id, which has any source) or is a boxed number
     whose field has a use where it has one ([plain_rebuild]).
   - [plain_analysis_within_statement]: where moreover the rebuild keeps
     every argument of every call of the unit ([unit_calls_ok] of
     [args_kept]: no call of a constant, and the witnesses of the callee
     have a parameter with a use at each position), the first rebuild
     gives no argument poison, and the unit passes [analysis_within] with
     the renaming of [plain_within_statement], given [unit_poison_ok].
     [plain_analysis_within_constants_statement] is the same with the
     premises of [plain_unit_poison_statement] in place of
     [unit_poison_ok]. The statements of
     FlambdaReaperUnboxingRefinesWithin3Spec.v follow with the premises
     of the class in place of [renaming_ok] and [analysis_within]
     ([plain_flow3_refines_cc_statement] and the five others), no premise
     relating the two analyses.

   [poison_field_example_statement]: a unit whose first rebuild gives a
   field of a block poison meets the premises of
   [plain_analysis_within_constants_statement] and passes
   [analysis_within]. [call_example_statement]: so does a unit that binds
   code and calls it.

   [unused_constants_statement]: a unit that returns an imported symbol
   is of the class, its first rebuild is the unit itself, and
   [facts_within_poison] holds with no renaming, but nothing reads a
   constant, so that the constants have no [any_usage] in the least
   tables: [unit_poison_ok] fails, and [analysis_within] with it for
   every renaming. Not every unit of the class passes [analysis_within];
   the statements above ask [unit_poison_ok], or that the constants have
   any usage. [auto_dead_call_statement]: with the flag [Auto], a call in
   code that nothing uses, whose callee is a parameter of that code, gets
   the aliases on any source of its callee, which has no use: the unit's
   tables with poison do not have them, and [unit_poison_ok] fails though
   the first rebuild deletes the code (so that
   [plain_unit_poison_statement] asks that the flag not be [Auto]). Both
   units pass the finer check of
   FlambdaReaperUnboxingRefinesWithin6Spec.v, which asks the conditions of
   [unit_poison_ok] of the facts of the first rebuilt unit alone.

   Not covered: arguments given poison, which need the parameters of the
   witnesses that the rebuild reads off the sources of the callee to be
   those that the least tables relate to the witness of the call. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaBindersSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperLeast FlambdaReaperLeastSpec FlambdaReaperLocalFields
  FlambdaReaperLocalFieldsSpec FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec.
From OxCamlFlambda2 Require FlambdaReaperCallingConventionsSpec
  FlambdaReaperNeverReturnsSpec.
Import ListNotations.

(* ======================================================================== *)
(* The calls whose arguments the rebuild keeps                              *)
(* ======================================================================== *)

(* Every call of a term (the bodies of code apart) satisfies [P]. *)
Fixpoint calls_ok (P : apply_expr -> bool) (e : expr) : bool :=
  match e with
  | Let _ _ _ body => calls_ok P body
  | Let_static _ body => calls_ok P body
  | Let_cont_non_recursive _ h body => handler_calls_ok P h && calls_ok P body
  | Let_cont_recursive handlers body =>
    forallb (fun '(_, h) => handler_calls_ok P h) handlers && calls_ok P body
  | Apply ap => P ap
  | Apply_cont _ | Switch _ _ | Invalid => true
  end
with handler_calls_ok (P : apply_expr -> bool) (h : continuation_handler)
    : bool :=
  match h with
  | Handler _ _ handler => calls_ok P handler
  end.

(* Every call of the unit, the bodies of its code included, satisfies
   [P]. *)
Definition unit_calls_ok (P : apply_expr -> bool) (e : expr) : bool :=
  match e with
  | Let_static bindings body =>
    forallb
      (fun binding =>
         match binding with
         | Bind_code _ c => calls_ok P (code_body c)
         | Bind_deleted_code _ | Bind_symbol _ _ => true
         end)
      bindings
    && calls_ok P body
  | _ => calls_ok P e
  end.

(* The rebuild keeps every argument of the call: its callee is not a
   constant, and the parameters of the witnesses of the callee have a
   use at every position ([arguments_used_by_known_arity_call] and
   [arguments_used_by_unknown_arity_call] of the rebuild). *)
Definition args_kept (F : facts) (sol : solution) (ap : apply_expr) : bool :=
  match ap_callee ap with
  | Const _ => false
  | Var _ | Symbol _ =>
    forallb (fun keep => keep)
      (match ap_call_kind ap with
       | Direct _ | Indirect_known_arity _ =>
         arguments_used_by_known_arity_call F sol
           (node_of_simple (ap_callee ap)) (ap_args ap)
       | Indirect_unknown_arity =>
         arguments_used_by_unknown_arity_call F sol
           (node_of_simple (ap_callee ap)) (ap_args_arity ap)
       end)
  end.

Definition plain_within_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (preserve_direct_calls : bool),
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ facts_within_poison (traverse_unit flag u e) T
          (rename_facts r
             (traverse_unit flag u
                (first_rebuild flag u e T cannot_change
                   preserve_direct_calls)))
        = true.

(* ======================================================================== *)
(* The fields given poison                                                  *)
(* ======================================================================== *)

(* The conditions of [poison_sites_met] on the fields of [F1]: each field
   of [F1] that [F] does not have meets [poison_constructor_ok].
   [poison_sites_met is_local F T F1] is this and the same of the
   arguments. *)
Definition constructor_sites_met (is_local : field -> bool) (F : facts)
    (T : tables) (F1 : facts) : bool :=
  forallb
    (fun '(b, relation, f) =>
       inb node_field_node_eq_dec (b, relation, f) (f_constructor F)
       || poison_constructor_ok is_local F T b relation f)
    (f_constructor F1).

Definition plain_constructor_sites_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (preserve_direct_calls : bool),
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ facts_within_poison (traverse_unit flag u e) T
          (rename_facts r
             (traverse_unit flag u
                (first_rebuild flag u e T cannot_change
                   preserve_direct_calls)))
        = true
      ∧ constructor_sites_met (fun _ => false) (traverse_unit flag u e) T
          (rename_facts r
             (traverse_unit flag u
                (first_rebuild flag u e T cannot_change
                   preserve_direct_calls)))
        = true.

(* ======================================================================== *)
(* Where no argument is given poison                                        *)
(* ======================================================================== *)

Definition plain_analysis_within_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (preserve_direct_calls : bool),
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    unit_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T)) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    unit_poison_ok (fun _ => false) (traverse_unit flag u e) T = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within (fun _ => false) r
          (traverse_unit flag u
             (first_rebuild flag u e T cannot_change preserve_direct_calls))
          (traverse_unit flag u e) T
        = true.

(* [unit_poison_ok] of a unit of the class, in its least tables with no
   local field, where the constants have any usage and the flag is not
   [Auto]. *)
Definition plain_unit_poison_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (preserve_direct_calls : bool),
    plain_unit e = true ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    flag <> Auto ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    unit_poison_ok (fun _ => false) (traverse_unit flag u e) T = true.

(* [plain_analysis_within_statement] with the conditions of
   [plain_unit_poison_statement] in place of [unit_poison_ok]. *)
Definition plain_analysis_within_constants_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (preserve_direct_calls : bool),
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    unit_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T)) e
    = true ->
    flag <> Auto ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within (fun _ => false) r
          (traverse_unit flag u
             (first_rebuild flag u e T cannot_change preserve_direct_calls))
          (traverse_unit flag u e) T
        = true.

(* The statements of FlambdaReaperUnboxingRefinesWithin3Spec.v with
   [plain_analysis_within_statement] in place of [renaming_ok] and
   [analysis_within], with no local field. *)
Definition plain_flow3_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool),
    in_flow_fragment e = true ->
    check_local_reads_used (fun _ => false) (traverse_unit flag u e) T = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    unit_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T)) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    unit_poison_ok (fun _ => false) (traverse_unit flag u e) T = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_flow3_observably_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool),
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_local_reads_used (fun _ => false) (traverse_unit flag u e) T = true ->
    check_field_used_exact (fun _ => false) (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    unit_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T)) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    unit_poison_ok (fun _ => false) (traverse_unit flag u e) T = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_flow3_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool),
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_field_used_exact (fun _ => false) (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    unit_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T)) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    unit_poison_ok (fun _ => false) (traverse_unit flag u e) T = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_never_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool),
    in_flow_fragment e = true ->
    check_local_reads_used (fun _ => false) (traverse_unit flag u e) T = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    unit_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T)) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    unit_poison_ok (fun _ => false) (traverse_unit flag u e) T = true ->
    calls_unboxing_unit_never_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns (solution_of_tables T)
         (unit_code_deps flag u e))
      (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_never_observably_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool),
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_local_reads_used (fun _ => false) (traverse_unit flag u e) T = true ->
    check_field_used_exact (fun _ => false) (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    unit_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T)) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    unit_poison_ok (fun _ => false) (traverse_unit flag u e) T = true ->
    calls_unboxing_unit_never_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns (solution_of_tables T)
         (unit_code_deps flag u e))
      (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_never_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool),
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_field_used_exact (fun _ => false) (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    unit_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T)) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    unit_poison_ok (fun _ => false) (traverse_unit flag u e) T = true ->
    calls_unboxing_unit_never_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns (solution_of_tables T)
         (unit_code_deps flag u e))
      (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).


(* ======================================================================== *)
(* A field given poison                                                     *)
(* ======================================================================== *)

(* [let x9 = 5 in let x10 = Make_block 0 [x9; 2] in let x11 = x10.(1) in
   return x11]: the field 0 of the block has no use, so that the first
   rebuild drops [x9] and gives the field poison. *)
Module FieldExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition unit_expr : expr :=
  Let 9 Value (Simple (Const (Tagged_immediate 5)))
    (Let 10 Value
       (Prim (Variadic (Make_block (Block_kind_values 0)))
          [Var 9; Const (Tagged_immediate 2)])
       (Let 11 Value
          (Prim (Unary (Block_load (Block_access_values None None Any_value)
                          Immutable 1)) [Var 10])
          (return_to 1 [Var 11]))).

Definition facts : facts := traverse_unit Never interface unit_expr.

Definition tables : tables :=
  match compute_least no_local facts 40 with
  | Some T => T
  | None => empty_tables
  end.

Definition cannot_change : list node :=
  FlambdaReaperCallingConventions.derive_cannot_change facts tables.

Definition first : expr :=
  first_rebuild Never interface unit_expr tables cannot_change true.

Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Never interface first.

End FieldExample.

(* The unit meets the premises of
   [plain_analysis_within_constants_statement], its first rebuild gives a
   field poison, and it passes [analysis_within] with no renaming. *)
Definition poison_field_example_statement : Prop :=
  plain_unit FieldExample.unit_expr = true
  ∧ plain_rebuild FieldExample.facts
      (solution_of_tables FieldExample.tables) true
      (should_preserve_of_flag Never) FieldExample.unit_expr
    = true
  ∧ unit_calls_ok
      (args_kept FieldExample.facts (solution_of_tables FieldExample.tables))
      FieldExample.unit_expr
    = true
  ∧ least_solution (fun _ => false) FieldExample.facts FieldExample.tables
  ∧ s_any_usage (solution_of_tables FieldExample.tables) Node_all_constants
    = true
  ∧ inb node_field_node_eq_dec
      (Node_variable 10%positive, Field_block 0 Value, Node_all_constants)
      (f_constructor FieldExample.facts1)
    = true
  ∧ inb node_field_node_eq_dec
      (Node_variable 10%positive, Field_block 0 Value, Node_all_constants)
      (f_constructor FieldExample.facts)
    = false
  ∧ analysis_within (fun _ => false) [] FieldExample.facts1
      FieldExample.facts FieldExample.tables
    = true.

(* ======================================================================== *)
(* A call                                                                   *)
(* ======================================================================== *)

(* The unit of FlambdaReaperTraversal.Examples.call_identity, which binds
   the identity code 20, makes a closure of it and calls it directly with
   a constant, with its code in [cannot_change]. *)
Module CallExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition unit_expr : expr :=
  FlambdaReaperTraversal.Examples.call_identity (Direct 20).

Definition facts : facts := traverse_unit Never interface unit_expr.

Definition tables : tables :=
  match compute_least no_local facts 40 with
  | Some T => T
  | None => empty_tables
  end.

Definition cannot_change : list node := [Node_code_id 20].

Definition first : expr :=
  first_rebuild Never interface unit_expr tables cannot_change true.

Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Never interface first.

End CallExample.

(* The unit meets the premises of
   [plain_analysis_within_constants_statement]: the rebuild keeps the
   argument of the call, whose parameter has a use; and it passes
   [analysis_within] with no renaming. *)
Definition call_example_statement : Prop :=
  plain_unit CallExample.unit_expr = true
  ∧ (∀ id : code_id,
       among id (static_names code_ids_bound CallExample.unit_expr) = true ->
       mem_node (Node_code_id id) CallExample.cannot_change = true)
  ∧ plain_rebuild CallExample.facts
      (solution_of_tables CallExample.tables) true
      (should_preserve_of_flag Never) CallExample.unit_expr
    = true
  ∧ unit_calls_ok
      (args_kept CallExample.facts (solution_of_tables CallExample.tables))
      CallExample.unit_expr
    = true
  ∧ least_solution (fun _ => false) CallExample.facts CallExample.tables
  ∧ s_any_usage (solution_of_tables CallExample.tables) Node_all_constants
    = true
  ∧ analysis_within (fun _ => false) [] CallExample.facts1
      CallExample.facts CallExample.tables
    = true.

(* ======================================================================== *)
(* The constants                                                            *)
(* ======================================================================== *)

(* A unit that returns the imported symbol 5. Nothing reads a constant,
   so that the constants have no [any_usage] in the least tables, and
   [unit_poison_ok] fails, though the first rebuild is the unit itself
   and gives nothing poison. *)
Module ConstantsExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition unit_expr : expr := return_to 1 [Symbol 5].

Definition facts : facts := traverse_unit Never interface unit_expr.

Definition tables : tables :=
  match compute_least no_local facts 40 with
  | Some T => T
  | None => empty_tables
  end.

Definition cannot_change : list node :=
  FlambdaReaperCallingConventions.derive_cannot_change facts tables.

Definition first : expr :=
  first_rebuild Never interface unit_expr tables cannot_change true.

Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Never interface first.

End ConstantsExample.

Definition unused_constants_statement : Prop :=
  plain_unit ConstantsExample.unit_expr = true
  ∧ plain_rebuild ConstantsExample.facts
      (solution_of_tables ConstantsExample.tables) true
      (should_preserve_of_flag Never) ConstantsExample.unit_expr
    = true
  ∧ least_solution (fun _ => false) ConstantsExample.facts
      ConstantsExample.tables
  ∧ ConstantsExample.first = ConstantsExample.unit_expr
  ∧ facts_within_poison ConstantsExample.facts ConstantsExample.tables
      (rename_facts [] ConstantsExample.facts1)
    = true
  ∧ (∀ r : list (node * node),
       analysis_within (fun _ => false) r ConstantsExample.facts1
         ConstantsExample.facts ConstantsExample.tables
       = false).

(* ======================================================================== *)
(* A call in deleted code, with [Auto]                                      *)
(* ======================================================================== *)

(* The unit of [CallExample] with also the code 21, which nothing uses and
   whose body calls the code 20 directly with its parameter 32 as the
   callee. With the flag [Auto], the traversal gives the call the aliases
   on any source of its callee ([add_apply]); [x32] has no use and no
   source. *)
Module AutoExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition dead_code : code :=
  Code [32] 33 6 7 (make_code_metadata [Singleton Value] [Singleton Value])
    (Apply {| ap_callee := Var 32; ap_call_kind := Direct 20;
              ap_args := [Var 32];
              ap_continuation := 6; ap_exn_continuation := 7;
              ap_exn_extra_args := [];
              ap_args_arity := [Singleton Value];
              ap_return_arity := [Singleton Value] |}).

Definition unit_expr : expr :=
  Let_static
    [Bind_code 20 FlambdaReaperTraversal.Examples.identity_code;
     Bind_code 21 dead_code]
    (Let 13 Value (Closure_of_set 40 [(40, 20)] [])
       (Let_cont_non_recursive 5
          (Handler [12] (make_handler_metadata [Value]) (return_to 1 [Var 12]))
          (Apply {| ap_callee := Var 13; ap_call_kind := Direct 20;
                    ap_args := [Const (Tagged_immediate 42)];
                    ap_continuation := 5; ap_exn_continuation := 2;
                    ap_exn_extra_args := [];
                    ap_args_arity := [Singleton Value];
                    ap_return_arity := [Singleton Value] |}))).

Definition facts : facts := traverse_unit Auto interface unit_expr.

Definition tables : tables :=
  match compute_least no_local facts 60 with
  | Some T => T
  | None => empty_tables
  end.

Definition cannot_change : list node := [Node_code_id 20; Node_code_id 21].

Definition first : expr :=
  first_rebuild Auto interface unit_expr tables cannot_change true.

Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface first.

End AutoExample.

(* The unit meets the premises of [plain_unit_poison_statement] but the
   flag, and the first rebuild deletes the code 21; [unit_poison_ok]
   fails at the alias on any source of [x32], which has no use, and with
   it [analysis_within] for every renaming. *)
Definition auto_dead_call_statement : Prop :=
  plain_unit AutoExample.unit_expr = true
  ∧ plain_rebuild AutoExample.facts (solution_of_tables AutoExample.tables)
      true (should_preserve_of_flag Auto) AutoExample.unit_expr
    = true
  ∧ least_solution (fun _ => false) AutoExample.facts AutoExample.tables
  ∧ s_any_usage (solution_of_tables AutoExample.tables) Node_all_constants
    = true
  ∧ unit_poison_ok (fun _ => false) AutoExample.facts AutoExample.tables
    = false
  ∧ (∀ r : list (node * node),
       analysis_within (fun _ => false) r AutoExample.facts1
         AutoExample.facts AutoExample.tables
       = false).
