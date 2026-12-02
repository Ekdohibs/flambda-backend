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

(* A finer form of the check [analysis_within] of
   FlambdaReaperUnboxingRefinesWithin3Spec.v, which asks the conditions of
   [unit_poison_ok] only of the facts of the first rebuilt unit, and that
   the constants have any usage only where the rules need it; and the
   finer check for the units of the plain class of
   FlambdaReaperUnboxingRefinesWithin4Spec.v in their least tables, for
   every flag, [Auto] included.

   This file is to be reviewed: the check [analysis_within_rebuilt] (with
   [rebuilt_constants_ok] and [rebuilt_poison_ok]), [unit_poison_reads_ok],
   [callees_used], the statements and the examples. The proofs are in
   FlambdaReaperUnboxingRefinesWithin6Proofs.v and
   FlambdaReaperUnboxingRefinesWithin6PoisonProofs.v, which need no
   review.

   [analysis_within is_local r F1 F T] asks [unit_poison_ok is_local F T]
   of every fact of [F], the facts of the unit: at a node with no use,
   which [poisoned_tables F T] gives any source and an alias to the
   constants, the rules on that fact ask nothing more. But the tables
   [poisoned_tables F T], pulled back by [r], are to be closed on the
   facts of the first rebuilt unit, [F1] renamed, alone: the facts of [F]
   that the first rebuild drops (code deleted, a [Let] dropped) are read
   by no rule there. So the check fails where such a fact does not meet
   [unit_poison_ok] (with the flag [Auto], a call in code that the first
   rebuild deletes, whose callee has no use: [auto_dead_call_statement]
   of FlambdaReaperUnboxingRefinesWithin5Spec.v), and where the constants
   have no any usage though no rule asks it ([unused_constants_statement]
   of the same file).

   [rebuilt_poison_ok is_local F T FF] asks the conditions of
   [unit_poison_ok] of the facts of [FF], the facts of the first rebuilt
   unit renamed: an alias on any source of a node with no use holds in
   [poisoned_tables F T]; a node with no use given as an argument goes to
   a call with a use, and no argument is given to such a node; a node
   that holds one with no use in a field has a source; no local field is
   read from a node with no use. Of the constants it asks
   [rebuilt_constants_ok]: any usage, or that none of the three rules
   that would ask it applies: the usages of a node with no use, which the
   alias of the node to the constants asks of the constants, are theirs;
   no field of a block with any usage is given poison; no argument is
   given poison to a call with any source.
   [analysis_within_rebuilt is_local r F1 F T] is [rebuilt_poison_ok] and
   [facts_poison_ok] of [F1] renamed by [r].

   [within_rebuilt_statement]: [analysis_within] implies the finer check.
   [rebuilt_closed_statement] and [rebuilt_used_reach_covered_statement]
   are [analysis_within_closed_statement] and
   [analysis_within_used_reach_covered_statement] with the finer check:
   the tables [pull_tables r (poisoned_tables F T)] are closed on the
   facts of [F1], [local_reads_used] holds of them, and so does
   [used_reach_covered]. The statements of
   FlambdaReaperUnboxingRefinesWithin3Spec.v follow with the finer check
   in place of [analysis_within]: [rebuilt_flow3_refines_cc_statement],
   [rebuilt_flow3_observably_local_statement],
   [rebuilt_flow3_refines_observably_statement],
   [rebuilt_never_refines_cc_statement],
   [rebuilt_never_observably_local_statement] and
   [rebuilt_never_refines_observably_statement].

   The plain class, in its least tables with no local field, for every
   flag:
   - [plain_unit_poison_reads_statement]: where the constants have any
     usage, the facts of the unit meet [unit_poison_reads_ok], the
     conditions of [unit_poison_ok] but that on the aliases on any
     source, which [Auto] gives the direct calls.
   - [plain_analysis_within_rebuilt_statement]: where moreover the rebuild
     keeps every argument of every call ([unit_calls_ok] of [args_kept])
     and the callees of the aliases on any source of the first rebuilt
     unit have a use ([callees_used]), the unit passes the finer check
     with the renaming of [plain_within_statement] of
     FlambdaReaperUnboxingRefinesWithin5Spec.v. Only [Auto] gives aliases
     on any source, to the direct calls ([add_apply]), so that
     [callees_used] asks that the callee of each direct call that the
     first rebuild keeps have a use. The statements of
     FlambdaReaperUnboxingRefinesWithin3Spec.v follow with these premises
     in place of [renaming_ok] and [analysis_within]
     ([plain_rebuilt_flow3_refines_cc_statement] and the five others).
   - [dead_read_statement]: the constants with any usage are needed: a
     unit of the class that reads a field of a block that nothing uses,
     and reads no constant, has no any usage of the constants and a node
     with no use and with usages in its least tables; the alias of that
     node to the constants in [poisoned_tables] asks these usages of the
     constants, and the finer check fails for every renaming, though the
     first rebuild drops the block and the read.

   [auto_rebuilt_example_statement]: the unit of
   [auto_dead_call_statement], which fails [analysis_within] for every
   renaming, passes the finer check with the renaming of the two runs of
   the traversal (the nodes that the traversal of the first rebuilt unit
   makes after the code 21, which it deletes, go to those that the
   traversal of the unit makes at the same place).
   [constants_rebuilt_example_statement]: so does the unit of
   [unused_constants_statement], with no renaming.
   [auto_args_example_statement]: the unit of [auto_dead_call_statement]
   with a dead call that gives no argument meets every premise of
   [plain_analysis_within_rebuilt_statement] with the flag [Auto], and
   fails [analysis_within] for every renaming.

   FlambdaReaperUnboxingRefinesWithin7Spec.v derives [callees_used] for the
   class, asks the arguments kept only at the calls that the first rebuild
   keeps, and gives a form of the check whose tables with poison alias to
   the constants only the nodes that the first rebuilt unit names. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec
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
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin5Spec.
From OxCamlFlambda2 Require FlambdaReaperCallingConventionsSpec
  FlambdaReaperNeverReturnsSpec.
Import ListNotations.

(* ======================================================================== *)
(* The check                                                                *)
(* ======================================================================== *)

Section Check.

Variable is_local : field -> bool.
Variable F : facts.
Variable T : tables.
(* The facts of the first rebuilt unit, renamed. *)
Variable FF : facts.

Local Abbreviation P := (solution_of_tables (poisoned_tables F T)).
Local Abbreviation unused := (fun n => mem_node n (unused_nodes F T)).
Local Abbreviation consts := Node_all_constants.

(* The constants have any usage, or no rule asks it: the usages of a node
   with no use, which [poisoned_tables F T] aliases to the constants, are
   usages of the constants; no field of a block with any usage is given
   poison, unless local; no argument is given poison to a call with any
   source. *)
Definition rebuilt_constants_ok : bool :=
  s_any_usage P consts
  || forallb (fun '(a, u) => negb (unused a) || s_usages P consts u)
       (t_usages T)
     && forallb
          (fun '(b, relation, f) =>
             negb (node_eqb f consts) || negb (s_any_usage P b)
             || is_local relation)
          (f_constructor FF)
     && forallb
          (fun '(f, _, w) =>
             negb (node_eqb f consts) || negb (s_any_source P w))
          (f_argument FF).

(* The conditions of [unit_poison_ok], asked of the facts of [FF]. *)
Definition rebuilt_poison_ok : bool :=
  rebuilt_constants_ok
  && forallb (fun '(c, t, f) => negb (unused c) || s_alias P t f)
       (f_alias_if_any_source FF)
  && forallb
       (fun '(f, _, b) =>
          (negb (unused f) || s_has_usage P b)
          && (negb (unused b) || s_any_usage P f))
       (f_argument FF)
  && forallb (fun '(b, _, f) => negb (unused f) || s_has_source P b)
       (f_constructor FF)
  && forallb (fun '(_, relation, b) => negb (unused b && is_local relation))
       (f_accessor FF).

End Check.

(* The analysis of [F1], renamed by [r], is within that of [F], [T] up to
   poison, the conditions on the nodes with no use asked of the facts of
   [F1] alone. *)
Definition analysis_within_rebuilt (is_local : field -> bool)
    (r : list (node * node)) (F1 F : facts) (T : tables) : bool :=
  rebuilt_poison_ok is_local F T (rename_facts r F1)
  && facts_poison_ok is_local F T (rename_facts r F1).

Definition within_rebuilt_statement : Prop :=
  ∀ (is_local : field -> bool) (r : list (node * node)) (F1 F : facts)
    (T : tables),
    analysis_within is_local r F1 F T = true ->
    analysis_within_rebuilt is_local r F1 F T = true.

(* ======================================================================== *)
(* The tables of the first rebuilt unit                                     *)
(* ======================================================================== *)

Definition rebuilt_closed_statement : Prop :=
  ∀ (is_local : field -> bool) (r : list (node * node)) (F1 F : facts)
    (T : tables),
    analysis_within_rebuilt is_local r F1 F T = true ->
    check_closed is_local F T = true ->
    check_local_reads_used is_local F T = true ->
    closed is_local (graph_of_facts F1)
      (solution_of_tables (pull_tables r (poisoned_tables F T)))
    ∧ local_reads_used is_local (graph_of_facts F1)
        (solution_of_tables (pull_tables r (poisoned_tables F T))).

Definition rebuilt_used_reach_covered_statement : Prop :=
  ∀ (is_local : field -> bool) (r : list (node * node)) (F1 F : facts)
    (T : tables) (e : expr),
    renaming_ok r e = true ->
    analysis_within_rebuilt is_local r F1 F T = true ->
    used_reach_covered F T F1 (pull_tables r (poisoned_tables F T)) e = true.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Definition rebuilt_flow3_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (r : list (node * node)),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    analysis_within_rebuilt is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition rebuilt_flow3_observably_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (r : list (node * node)),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    analysis_within_rebuilt is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition rebuilt_flow3_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (r : list (node * node)),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    analysis_within_rebuilt is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition rebuilt_never_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (r : list (node * node)),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    analysis_within_rebuilt is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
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

Definition rebuilt_never_observably_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (r : list (node * node)),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    analysis_within_rebuilt is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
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

Definition rebuilt_never_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (r : list (node * node)),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    analysis_within_rebuilt is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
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
(* The plain class                                                          *)
(* ======================================================================== *)

Section Reads.

Variable is_local : field -> bool.
Variable F : facts.
Variable T : tables.

Local Abbreviation P := (solution_of_tables (poisoned_tables F T)).
Local Abbreviation unused := (fun n => mem_node n (unused_nodes F T)).
Local Abbreviation consts := Node_all_constants.

(* [unit_poison_ok] but its condition on the aliases on any source: the
   constants have any usage, and the conditions on the arguments, the
   fields and the reads hold of every fact of [F]. *)
Definition unit_poison_reads_ok : bool :=
  mem_node consts (t_any_usage T)
  && forallb
       (fun '(f, _, b) =>
          (negb (unused f) || s_has_usage P b)
          && (negb (unused b) || s_any_usage P f))
       (f_argument F)
  && forallb (fun '(b, _, f) => negb (unused f) || s_has_source P b)
       (f_constructor F)
  && forallb (fun '(_, relation, b) => negb (unused b && is_local relation))
       (f_accessor F).

End Reads.

(* The callee of every alias on any source of [F1] is not a node that the
   traversal makes, and has a use in [T]: with [Auto], the callees of the
   direct calls of the first rebuilt unit, which a renaming of made nodes
   leaves as they are. *)
Definition callees_used (T : tables) (F1 : facts) : bool :=
  forallb
    (fun '(c, _, _) =>
       match c with
       | Node_made _ => false
       | _ => mem_node c (t_has_usage T)
       end)
    (f_alias_if_any_source F1).

(* [unit_poison_reads_ok] of a unit of the class, in its least tables with
   no local field, where the constants have any usage, for every flag. *)
Definition plain_unit_poison_reads_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (preserve_direct_calls : bool),
    plain_unit e = true ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    unit_poison_reads_ok (fun _ => false) (traverse_unit flag u e) T = true.

(* [plain_analysis_within_constants_statement] of
   FlambdaReaperUnboxingRefinesWithin5Spec.v with the finer check, for
   every flag, where the callees of the aliases on any source of the
   first rebuilt unit have a use. *)
Definition plain_analysis_within_rebuilt_statement : Prop :=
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
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    callees_used T
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
    = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within_rebuilt (fun _ => false) r
          (traverse_unit flag u
             (first_rebuild flag u e T cannot_change preserve_direct_calls))
          (traverse_unit flag u e) T
        = true.

(* The statements of FlambdaReaperUnboxingRefinesWithin3Spec.v with the
   premises of [plain_analysis_within_rebuilt_statement] in place of
   [renaming_ok] and [analysis_within], with no local field. *)
Definition plain_rebuilt_flow3_refines_cc_statement : Prop :=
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
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    callees_used T
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
    = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_rebuilt_flow3_observably_local_statement : Prop :=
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
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    callees_used T
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
    = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_rebuilt_flow3_refines_observably_statement : Prop :=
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
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    callees_used T
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
    = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_rebuilt_never_refines_cc_statement : Prop :=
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
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    callees_used T
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
    = true ->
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

Definition plain_rebuilt_never_observably_local_statement : Prop :=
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
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    callees_used T
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
    = true ->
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

Definition plain_rebuilt_never_refines_observably_statement : Prop :=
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
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    callees_used T
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
    = true ->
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
(* Examples                                                                 *)
(* ======================================================================== *)

(* The renaming of the unit of [auto_dead_call_statement]: the traversal
   of the first rebuilt unit, which has no code 21, makes the nodes of the
   call of the unit and of its apply dep 11 numbers lower than the
   traversal of the unit. *)
Definition auto_renaming : list (node * node) :=
  map (fun '(a, b) => (Node_made a, Node_made b))
    [(9, 20); (10, 21); (11, 22); (12, 23); (13, 24)]%positive.

(* The unit fails [analysis_within] for every renaming, and passes the
   finer check with [auto_renaming]. *)
Definition auto_rebuilt_example_statement : Prop :=
  renaming_ok auto_renaming AutoExample.unit_expr = true
  ∧ analysis_within_rebuilt (fun _ => false) auto_renaming
      AutoExample.facts1 AutoExample.facts AutoExample.tables
    = true
  ∧ (∀ r : list (node * node),
       analysis_within (fun _ => false) r AutoExample.facts1
         AutoExample.facts AutoExample.tables
       = false).

(* The unit of [AutoExample] where the dead call gives no argument, so that
   the rebuild keeps the arguments of every call ([args_kept]; the dead
   code is never run, and its call need not match the arity of the code
   20). *)
Module AutoArgsExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition dead_code : code :=
  Code [32] 33 6 7 (make_code_metadata [Singleton Value] [Singleton Value])
    (Apply {| ap_callee := Var 32; ap_call_kind := Direct 20;
              ap_args := [];
              ap_continuation := 6; ap_exn_continuation := 7;
              ap_exn_extra_args := [];
              ap_args_arity := [];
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

End AutoArgsExample.

(* The unit meets the premises of [plain_analysis_within_rebuilt_statement]
   with the flag [Auto], fails [unit_poison_ok] (at the aliases on any
   source of [x32]), and with it [analysis_within] for every renaming, and
   passes the finer check with [auto_renaming]. *)
Definition auto_args_example_statement : Prop :=
  plain_unit AutoArgsExample.unit_expr = true
  ∧ (∀ id : code_id,
       among id (static_names code_ids_bound AutoArgsExample.unit_expr)
       = true ->
       mem_node (Node_code_id id) AutoArgsExample.cannot_change = true)
  ∧ plain_rebuild AutoArgsExample.facts
      (solution_of_tables AutoArgsExample.tables) true
      (should_preserve_of_flag Auto) AutoArgsExample.unit_expr
    = true
  ∧ unit_calls_ok
      (args_kept AutoArgsExample.facts
         (solution_of_tables AutoArgsExample.tables))
      AutoArgsExample.unit_expr
    = true
  ∧ least_solution (fun _ => false) AutoArgsExample.facts
      AutoArgsExample.tables
  ∧ s_any_usage (solution_of_tables AutoArgsExample.tables)
      Node_all_constants
    = true
  ∧ callees_used AutoArgsExample.tables AutoArgsExample.facts1 = true
  ∧ unit_poison_ok (fun _ => false) AutoArgsExample.facts
      AutoArgsExample.tables
    = false
  ∧ (∀ r : list (node * node),
       analysis_within (fun _ => false) r AutoArgsExample.facts1
         AutoArgsExample.facts AutoArgsExample.tables
       = false)
  ∧ renaming_ok auto_renaming AutoArgsExample.unit_expr = true
  ∧ analysis_within_rebuilt (fun _ => false) auto_renaming
      AutoArgsExample.facts1 AutoArgsExample.facts AutoArgsExample.tables
    = true.

(* The unit fails [analysis_within] for every renaming, and passes the
   finer check with no renaming, its constants having no any usage. *)
Definition constants_rebuilt_example_statement : Prop :=
  s_any_usage (solution_of_tables ConstantsExample.tables) Node_all_constants
  = false
  ∧ analysis_within_rebuilt (fun _ => false) [] ConstantsExample.facts1
      ConstantsExample.facts ConstantsExample.tables
    = true
  ∧ (∀ r : list (node * node),
       analysis_within (fun _ => false) r ConstantsExample.facts1
         ConstantsExample.facts ConstantsExample.tables
       = false).

(* ======================================================================== *)
(* A dead read, with no any usage of the constants                         *)
(* ======================================================================== *)

(* [let x10 = Make_block 0 [Symbol 5] in let x11 = x10.(0) in return
   (Symbol 5)], with the flag [Auto]: nothing reads a constant, and
   nothing uses [x10] or [x11], which the first rebuild drops, so that it
   is the unit of [unused_constants_statement]. The least tables give
   [x10], the base of a read with no any usage, its own usages, and no
   use; [poisoned_tables] aliases [x10] to the constants, which do not
   have these usages. *)
Module DeadReadExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition unit_expr : expr :=
  Let 10 Value
    (Prim (Variadic (Make_block (Block_kind_values 0))) [Symbol 5])
    (Let 11 Value
       (Prim (Unary (Block_load (Block_access_values None None Any_value)
                       Immutable 0)) [Var 10])
       (return_to 1 [Symbol 5])).

Definition facts : facts := traverse_unit Auto interface unit_expr.

Definition tables : tables :=
  match compute_least no_local facts 40 with
  | Some T => T
  | None => empty_tables
  end.

Definition cannot_change : list node :=
  FlambdaReaperCallingConventions.derive_cannot_change facts tables.

Definition first : expr :=
  first_rebuild Auto interface unit_expr tables cannot_change true.

Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface first.

End DeadReadExample.

(* The unit is of the class, in its least tables, and its first rebuild
   is within it up to poison with no renaming, but the constants have no
   any usage and [x10], which has no use, has usages that the constants
   do not: the finer check fails for every renaming. *)
Definition dead_read_statement : Prop :=
  plain_unit DeadReadExample.unit_expr = true
  ∧ plain_rebuild DeadReadExample.facts
      (solution_of_tables DeadReadExample.tables) true
      (should_preserve_of_flag Auto) DeadReadExample.unit_expr
    = true
  ∧ least_solution (fun _ => false) DeadReadExample.facts
      DeadReadExample.tables
  ∧ s_any_usage (solution_of_tables DeadReadExample.tables)
      Node_all_constants
    = false
  ∧ DeadReadExample.first = ConstantsExample.unit_expr
  ∧ facts_within_poison DeadReadExample.facts DeadReadExample.tables
      (rename_facts [] DeadReadExample.facts1)
    = true
  ∧ (∀ r : list (node * node),
       analysis_within_rebuilt (fun _ => false) r DeadReadExample.facts1
         DeadReadExample.facts DeadReadExample.tables
       = false).
