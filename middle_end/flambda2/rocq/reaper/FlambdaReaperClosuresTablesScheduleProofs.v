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

(* The proofs of FlambdaReaperClosuresTablesScheduleSpec.v: those of
   FlambdaReaperClosuresTablesProofs.v, with the one allocation point of
   the closures of the unit in the tables of the schedule
   ([sched_one_allocation_unaliased]) in place of that of the least
   solution. Nothing here needs review. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaNameAbstractionSpec FlambdaReaperGraphSpec FlambdaReaperTraversal
  FlambdaReaperSolution FlambdaReaperFlowSpec FlambdaReaperLeastSpec
  FlambdaReaperRebuild FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesSpec FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesClosuresSpec FlambdaReaperClosuresTablesSpec
  FlambdaReaperSolutionProofs FlambdaReaperScheduleSpec
  FlambdaReaperClosuresTablesScheduleSpec.
From OxCamlFlambda2 Require FlambdaReaperLeast FlambdaReaperFlowProofs
  FlambdaReaperTypesSpec FlambdaReaperTypesTraversalSpec
  FlambdaReaperTypesTraversalProofs
  FlambdaReaperTypesTraversalUnaliasedProofs
  FlambdaReaperUnboxingRefinesClosuresProofs FlambdaReaperScheduleProofs
  FlambdaReaperClosuresTablesProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules. *)
Module SCH.
  Import FlambdaReaperScheduleProofs.
  Abbreviation schedule_derivable := schedule_derivable (only parsing).
End SCH.
Module TTP.
  Import FlambdaReaperTypesTraversalProofs.
  Abbreviation function_slots_of_sets_traversal :=
    function_slots_of_sets_traversal (only parsing).
  Abbreviation function_slots_mutual_traversal :=
    function_slots_mutual_traversal (only parsing).
  Abbreviation rinv_fold := rinv_fold (only parsing).
  Abbreviation sfs_iff := sfs_iff (only parsing).
  Abbreviation ok_derivable := ok_derivable (only parsing).
  Abbreviation is_closure := is_closure (only parsing).
End TTP.
Module TUP.
  Import FlambdaReaperTypesTraversalUnaliasedProofs.
  Abbreviation closures_unaliased_traversal :=
    closures_unaliased_traversal (only parsing).
End TUP.
Module CT.
  Import FlambdaReaperClosuresTablesProofs.
  Abbreviation frag_mono := frag_mono (only parsing).
  Abbreviation changed_decls_renamed := changed_decls_renamed (only parsing).
  Abbreviation changed_leaves_distinct := changed_leaves_distinct
    (only parsing).
  Abbreviation option_code_eqb_refl := option_code_eqb_refl (only parsing).
  Abbreviation closure_let_self := closure_let_self (only parsing).
  Abbreviation rebuild_repr_fixed_refines_cc_never_returns :=
    RCP.rebuild_repr_fixed_refines_cc_never_returns (only parsing).
  Abbreviation rebuild_repr_fixed_observably_never_returns :=
    RCP.rebuild_repr_fixed_observably_never_returns (only parsing).
  Abbreviation rebuild_repr_fixed_local_never_returns :=
    RCP.rebuild_repr_fixed_local_never_returns (only parsing).
End CT.
Module RCP.
  Abbreviation rebuild_repr_fixed_refines_cc_never_returns :=
    CT.rebuild_repr_fixed_refines_cc_never_returns (only parsing).
  Abbreviation rebuild_repr_fixed_observably_never_returns :=
    CT.rebuild_repr_fixed_observably_never_returns (only parsing).
  Abbreviation rebuild_repr_fixed_local_never_returns :=
    CT.rebuild_repr_fixed_local_never_returns (only parsing).
End RCP.

Ltac split_bools :=
  repeat match goal with
  | H : (_ && _) = true |- _ => apply andb_true_iff in H as [? ?]
  | |- (_ && _) = true => apply andb_true_iff; split
  end.

(* A closure of the unit has one allocation point in the tables of the
   schedule: no tuple gives it any source nor another source, as the
   rules derive none, whatever the guards. *)
Lemma sched_one_allocation_unaliased (is_local : field -> bool) (F : facts)
    (T : tables) (tcr : list node) :
  schedule_solution is_local F T ->
  FlambdaReaperTypesTraversalSpec.function_slots_of_sets (graph_of_facts F) ->
  FlambdaReaperTypesSpec.function_slots_mutual (graph_of_facts F) ->
  FlambdaReaperTypesTraversalSpec.closures_unaliased (graph_of_facts F) ->
  FlambdaReaperTypesTraversalSpec.changed_closures_one_allocation
    (graph_of_facts F) (solution_of_tables T) tcr.
Proof.
  intros [Hreach _] Hsets Hmut Hu x b g _ Hxb.
  pose proof (fun (a : atom) (H : holds (solution_of_tables T) a = true) =>
                TTP.ok_derivable is_local (graph_of_facts F)
                  (solution_of_tables FlambdaReaperLeast.empty_tables)
                  (proj1 Hsets) Hmut Hu a
                  (SCH.schedule_derivable is_local F T a Hreach H)) as Hok.
  assert (Hc : TTP.is_closure (graph_of_facts F) b)
    by (exists x, g; exact Hxb).
  intros [Hany | (y & z & Hy & _ & Hz & _ & Hne)].
  - exact (Hok (Atom_any_source b) Hany Hc).
  - apply Hne.
    rewrite (Hok (Atom_sources b y) Hy Hc), (Hok (Atom_sources b z) Hz Hc).
    reflexivity.
Qed.

Theorem schedule_changed_slot_current : schedule_changed_slot_current_statement.
Proof.
  intros is_local u e T dominated to_unbox tcr x slot decls vs r Hflow Hwfu
    Honce Hsched Hdom Hx Hlk.
  set (F := traverse_unit Auto u e) in *.
  pose proof (TTP.function_slots_of_sets_traversal u e Hflow Hwfu Honce)
    as Hsets.
  pose proof (TTP.function_slots_mutual_traversal u e Hflow Hwfu Honce)
    as Hmut.
  pose proof (TUP.closures_unaliased_traversal u e Hflow Hwfu Honce) as Hu.
  pose proof (sched_one_allocation_unaliased is_local F T tcr
                Hsched Hsets Hmut Hu) as Hone.
  pose proof (check_closed_sound is_local F T (proj2 Hsched)) as Hc.
  pose proof (CT.closure_let_self u e x slot decls vs Hflow Hwfu Hx) as Hxx.
  unfold unit_changed_representations in Hlk.
  destruct (TTP.rinv_fold is_local F T (bound_code_my_closures e) dominated
              to_unbox tcr Hc Hsets Hmut Hdom Hone (fresh_name (slots_of e)))
    as (seen & Hinv1 & _).
  destruct (Hinv1 (Node_variable x) r slot (Node_variable x) Hxx Hlk)
    as (x0 & _ & Hcur & _).
  pose proof (proj1 (TTP.sfs_iff F Hsets x0 (Node_variable x) (cr_current r))
                Hcur) as Hx0.
  destruct Hsets as (_ & Hinj & Hcl).
  pose proof (proj2 (Hcl x0 (Node_variable x) (Node_variable x) (cr_current r)
                       slot Hx0) Hxx) as Hx0s.
  exact (Hinj x0 (Node_variable x) slot (cr_current r) Hx0s Hx0).
Qed.

Theorem schedule_repr_unboxing_frag_sound :
  schedule_repr_unboxing_frag_sound_statement.
Proof.
  intros nr is_local u e T cannot_change code_deps dominated to_unbox tcr
    Hflow Hwfu Honce Hsched Hdom H.
  unfold repr_unboxing_frag_nr in H. unfold repr_unboxing_nr.
  apply andb_true_iff in H as [H Huses]. rewrite Huses, andb_true_r.
  refine (proj1 (CT.frag_mono _ _ _ _ _ _ _ _ _ _ (let_bindings e) _) e [] []
            (fun p Hp => Hp) H).
  intros x kind d body r Hx Hch Hfrag.
  destruct d as [s | p args | id vs | slot decls vs | w c | pf w c | mf mt c];
    cbn [changed_set_frag_ok] in Hfrag; try discriminate Hfrag.
  unfold changed_name, changed_of_node in Hch.
  pose proof (schedule_changed_slot_current is_local u e T dominated to_unbox
    tcr x slot
                decls vs r Hflow Hwfu Honce Hsched Hdom Hx Hch) as Hslot.
  pose proof (CT.changed_decls_renamed is_local _ T dominated to_unbox tcr e x
    slot
                decls vs _ r Hx Hch) as Hren.
  pose proof (CT.changed_leaves_distinct is_local _ T dominated to_unbox tcr e
    _ r
                Hch) as Hdist.
  cbn [changed_set_ok]. split_bools; try assumption.
  - rewrite Hslot. apply Pos.eqb_refl.
  - unfold current_slot. rewrite <- Hslot, Hren. apply CT.option_code_eqb_refl.
Qed.

Theorem schedule_repr_frag_refines_cc : schedule_repr_frag_refines_cc_statement.
Proof.
  intros is_local u e T cannot_change dominated to_unbox tcr pdc nr Hloc Hflow
    Hwfu Honce Hsched Hcc Hdom Hfrag Hreads.
  exact (RCP.rebuild_repr_fixed_refines_cc_never_returns Auto is_local u e T
           cannot_change dominated to_unbox tcr pdc nr Hloc Hflow Hcc
           (schedule_repr_unboxing_frag_sound nr is_local u e T cannot_change _
              dominated to_unbox tcr Hflow Hwfu Honce Hsched Hdom Hfrag)
           Hreads).
Qed.

Theorem schedule_repr_frag_observably : schedule_repr_frag_observably_statement.
Proof.
  intros is_local u e T cannot_change dominated to_unbox tcr pdc nr Hloc Hproj
    Hflow Hany Hres Hwfu Honce Hexits Hsched Hcc Hexact Hccc Hwidgets Hdom
    Hfrag Hreads.
  exact (RCP.rebuild_repr_fixed_observably_never_returns Auto is_local u e T
           cannot_change dominated to_unbox tcr pdc nr Hloc Hproj Hflow Hany
           Hres Hwfu Hexits Hcc Hexact Hccc Hwidgets
           (schedule_repr_unboxing_frag_sound nr is_local u e T cannot_change _
              dominated to_unbox tcr Hflow Hwfu Honce Hsched Hdom Hfrag)
           Hreads).
Qed.

Theorem schedule_repr_frag_local : schedule_repr_frag_local_statement.
Proof.
  intros is_local u e T cannot_change dominated to_unbox tcr pdc nr Hloc Hflow
    Hany Hres Hwfu Honce Hexits Hsched Hcc Hlocal Hexact Hccc Hwidgets Hdom
    Hfrag Hreads.
  exact (RCP.rebuild_repr_fixed_local_never_returns Auto is_local u e T
           cannot_change dominated to_unbox tcr pdc nr Hloc Hflow Hany Hres
           Hwfu Hexits Hcc Hlocal Hexact Hccc Hwidgets
           (schedule_repr_unboxing_frag_sound nr is_local u e T cannot_change _
              dominated to_unbox tcr Hflow Hwfu Honce Hsched Hdom Hfrag)
           Hreads).
Qed.
