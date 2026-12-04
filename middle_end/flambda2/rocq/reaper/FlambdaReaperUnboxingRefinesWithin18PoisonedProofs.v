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
(* [plain_analysis_within_read_poisoned_statement] of
   FlambdaReaperUnboxingRefinesWithin12ArgsSpec.v for the tables of the
   compiler's schedule. Nothing here needs review: the proof of
   FlambdaReaperUnboxingRefinesWithin12ArgsProofs.v reads of least tables
   that they are closed, [plain_unit_reads_rest], [plain_callees_used] and
   the fields given poison of [constructor_sites_from], which hold of the
   tables of the schedule
   (FlambdaReaperUnboxingRefinesWithin18ReadsProofs.v,
   FlambdaReaperUnboxingRefinesWithin18CalleesProofs.v,
   FlambdaReaperUnboxingRefinesWithin18ValuedProofs.v). *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaBindersSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperLeast FlambdaReaperLocalFields FlambdaReaperLocalFieldsSpec
  FlambdaReaperSolutionSpec FlambdaReaperSolutionProofs
  FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin5Spec
  FlambdaReaperUnboxingRefinesWithin6Spec
  FlambdaReaperUnboxingRefinesWithin7Spec
  FlambdaReaperUnboxingRefinesWithin8Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesWithin10Spec
  FlambdaReaperUnboxingRefinesWithin12Spec
  FlambdaReaperUnboxingRefinesWithin12ArgsSpec.
From OxCamlFlambda2 Require FlambdaReaperLeastProofs
  FlambdaReaperUnboxingRefinesWithinProofs
  FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin5Proofs
  FlambdaReaperUnboxingRefinesWithin6Proofs
  FlambdaReaperUnboxingRefinesWithin7Proofs
  FlambdaReaperUnboxingRefinesWithin9PoisonProofs
  FlambdaReaperUnboxingRefinesWithin9Proofs
  FlambdaReaperUnboxingRefinesWithin10Proofs
  FlambdaReaperUnboxingRefinesWithin12ShapeProofs
  FlambdaReaperUnboxingRefinesWithin12Proofs
  FlambdaReaperWrapperShapeProofs
  FlambdaReaperCallingConventionsProofs
  FlambdaReaperUnboxingRefinesWithin12ArgsProofs
  FlambdaReaperUnboxingRefinesClosuresScheduleProofs
  FlambdaReaperUnboxingRefinesWithin18CalleesProofs
  FlambdaReaperUnboxingRefinesWithin18ReadsProofs
  FlambdaReaperUnboxingRefinesWithin18ValuedProofs
  FlambdaReaperUnboxingRefinesWithin18NonvalueProofs.
From OxCamlFlambda2 Require Import FlambdaReaperLeastSpec
  FlambdaReaperWrapperSpec
  FlambdaReaperUnboxingRefinesWithin4SimProofs
  FlambdaReaperUnboxingRefinesWithin10PoisProofs
  FlambdaReaperUnboxingRefinesWithin10SimProofs
  FlambdaReaperUnboxingRefinesWithin10RebuiltProofs.
From OxCamlFlambda2 Require Import FlambdaReaperScheduleSpec.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module LP.
  Import FlambdaReaperLeastProofs.
  Abbreviation check_least_sound := check_least_sound (only parsing).
End LP.
Module W3P.
  Import FlambdaReaperUnboxingRefinesWithin3Proofs.
  Abbreviation in_unused := in_unused (only parsing).
  Abbreviation P_any_source := P_any_source (only parsing).
  Abbreviation P_has_usage := P_has_usage (only parsing).
  Abbreviation P_any_usage := P_any_usage (only parsing).
  Abbreviation inb_In := inb_In (only parsing).
  Abbreviation poison_argument_spec := poison_argument_spec (only parsing).
  Abbreviation unused_has_usage := unused_has_usage (only parsing).
  Abbreviation poison_constructor_spec :=
    poison_constructor_spec (only parsing).
End W3P.
Module W5P.
  Import FlambdaReaperUnboxingRefinesWithin5Proofs.
  Abbreviation no_local_slots := no_local_slots (only parsing).
End W5P.
Module W6P.
  Import FlambdaReaperUnboxingRefinesWithin6Proofs.
  Abbreviation aliases_of_callees := aliases_of_callees (only parsing).
  Abbreviation facts_poison_of_within := facts_poison_of_within (only parsing).
End W6P.
Module W7P.
  Import FlambdaReaperUnboxingRefinesWithin7Proofs.
  Abbreviation plain_callees_used := plain_callees_used (only parsing).
End W7P.
Module W9PP.
  Import FlambdaReaperUnboxingRefinesWithin9PoisonProofs.
  Abbreviation in_read := in_read (only parsing).
  Abbreviation of_P0 := of_P0 (only parsing).
  Abbreviation asked_aias := asked_aias (only parsing).
End W9PP.
Module W9P.
  Import FlambdaReaperUnboxingRefinesWithin9Proofs.
  Abbreviation reads_rest := reads_rest (only parsing).
  Abbreviation usages_of_read := usages_of_read (only parsing).
  Abbreviation unused_argument_poison := unused_argument_poison (only parsing).
  Abbreviation plain_unit_reads_rest := plain_unit_reads_rest (only parsing).
  Abbreviation read_flow3_refines_cc := read_flow3_refines_cc (only parsing).
  Abbreviation read_flow3_observably_local :=
    read_flow3_observably_local (only parsing).
  Abbreviation read_flow3_refines_observably :=
    read_flow3_refines_observably (only parsing).
  Abbreviation read_never_refines_cc := read_never_refines_cc (only parsing).
  Abbreviation read_never_observably_local :=
    read_never_observably_local (only parsing).
  Abbreviation read_never_refines_observably :=
    read_never_refines_observably (only parsing).
End W9P.
Module W10R.
  Import FlambdaReaperUnboxingRefinesWithin10RebuiltProofs.
  Abbreviation plain_unit_facts_rebuilt :=
    plain_unit_facts_rebuilt (only parsing).
End W10R.
Module W10P.
  Import FlambdaReaperUnboxingRefinesWithin10Proofs.
  Abbreviation mask_arguments_nil := mask_arguments_nil (only parsing).
  Abbreviation pois_argument_inv := pois_argument_inv (only parsing).
  Abbreviation nodes_argument := nodes_argument (only parsing).
  Abbreviation consts_source_unit := consts_source_unit (only parsing).
End W10P.
Module W12Sh.
  Import FlambdaReaperUnboxingRefinesWithin12ShapeProofs.
  Abbreviation rebuilt_good := rebuilt_good (only parsing).
End W12Sh.
Module W12P.
  Import FlambdaReaperUnboxingRefinesWithin12Proofs.
  Abbreviation asked_usages := asked_usages (only parsing).
End W12P.

Module W12A.
  Import FlambdaReaperUnboxingRefinesWithin12ArgsProofs.
  Abbreviation rebuild_arguments_reached :=
    rebuild_arguments_reached (only parsing).
  Abbreviation APr := APr (only parsing).
  Abbreviation APu := APu (only parsing).
  Abbreviation rebuild_arguments_unused_reached :=
    rebuild_arguments_unused_reached (only parsing).
End W12A.
Module W18N.
  Import FlambdaReaperUnboxingRefinesWithin18NonvalueProofs.
  Abbreviation asked_usages := asked_usages (only parsing).
End W18N.
Module W18.
  Import FlambdaReaperUnboxingRefinesWithin18CalleesProofs.
  Abbreviation sched_plain_callees_used :=
    sched_plain_callees_used (only parsing).
End W18.
Module W18R.
  Import FlambdaReaperUnboxingRefinesWithin18ReadsProofs.
  Abbreviation sched_plain_unit_reads_rest :=
    sched_plain_unit_reads_rest (only parsing).
End W18R.
Module W18V.
  Import FlambdaReaperUnboxingRefinesWithin18ValuedProofs.
  Abbreviation constructor_sites_from :=
    constructor_sites_from (only parsing).
End W18V.

Local Abbreviation consts := Node_all_constants.

Section Poisoned.

Variable T : tables.
Variables L1 L : list fact.
Variable r : list (node * node).

Local Abbreviation F := (facts_of_list L).
Local Abbreviation FF := (rename_facts r (facts_of_list L1)).
Local Abbreviation S := (solution_of_tables T).
Local Abbreviation P := (solution_of_tables (poisoned_tables F T)).
Local Abbreviation U := (unused_nodes F T).
Local Abbreviation AP := (W12A.APr F T).

Hypothesis HL : schedule_solution (fun _ => false) F T.
Hypothesis Hok : ∀ g, g ∈ L1 -> fact_ok S AP (rename_fact r g) L.
Hypothesis Hreads : W9P.reads_rest (fun _ => false) F T = true.

(* The call of an argument of the unit with no use has a use. *)
Lemma unused_argument_call (s : node) (i : nat) (w : node) :
  Fact_argument s i w ∈ L -> s_has_usage S s = false ->
  s_has_usage S w = true.
Proof.
  intros Hin Hs. apply (proj2 (fol_argument L s i w)) in Hin.
  pose proof Hreads as Hu. unfold W9P.reads_rest in Hu. cbv zeta in Hu.
  apply andb_true_iff in Hu as [Hu _]. apply andb_true_iff in Hu as [Har _].
  rewrite forallb_forall in Har. specialize (Har _ Hin).
  cbv beta iota in Har. apply andb_true_iff in Har as [Har _].
  assert (HU : s ∈ U).
  { apply (proj2 (W3P.in_unused F T s)). split; [ | exact Hs ].
    apply in_or_app. right. exact (W10P.nodes_argument F s i w Hin). }
  rewrite (proj2 (mem_node_In _ _) HU) in Har. cbn [negb orb] in Har.
  rewrite (W3P.P_has_usage F T w) in Har. exact Har.
Qed.

(* The arguments given poison meet [poison_argument_ok]: where they have
   no use, by [unused_argument_poison_statement] of
   FlambdaReaperUnboxingRefinesWithin9Spec.v; otherwise by
   [poison_args_ok]. *)
Lemma sites_met_poisoned :
  poison_sites_met (fun _ => false) F T FF = true.
Proof.
  unfold poison_sites_met. apply andb_true_iff. split.
  - exact (W18V.constructor_sites_from T L1 L r AP HL Hok).
  - apply forallb_forall. intros [[x i] y] Hin.
    cbn [rename_facts f_argument] in Hin.
    apply in_map_iff in Hin as ([[f0 i'] w] & Heq & Hin).
    injection Heq as <- <- <-. apply fol_argument in Hin.
    destruct (Hok _ Hin) as [H | (g & Hg & Hp)]; cbn [rename_fact map_fact]
      in *.
    + apply orb_true_iff. left. apply inb_true, fol_argument. exact H.
    + apply orb_true_iff. right.
      destruct (W10P.pois_argument_inv _ _ _ _ _ _ Hp)
        as (Ef & s & -> & [HA | HA]); rewrite Ef.
      * exact (W9P.unused_argument_poison (fun _ => false) F T s i'
                 (renamed r w) (proj2 HL) (proj2 (fol_argument L _ _ _) Hg)
                 HA (unused_argument_call s i' (renamed r w) Hg HA)).
      * unfold poison_args_ok in HA. rewrite forallb_forall in HA.
        specialize (HA _ (proj2 (fol_argument L _ _ _) Hg)).
        cbv beta iota in HA. rewrite node_eqb_refl in HA.
        cbn [negb orb] in HA. exact HA.
Qed.

(* With the any usage of the constants, [read_poison_ok] holds. *)
Lemma read_poison_any :
  facts_poison_ok (fun _ => false) F T FF = true ->
  s_any_usage S consts = true ->
  forallb
    (fun '(c, t, f) => negb (mem_node c U) || s_alias P t f)
    (f_alias_if_any_source FF)
  = true ->
  read_poison_ok (fun _ => false) F T FF = true.
Proof.
  intros Hfp Hcu Hal.
  pose proof Hfp as Hf. unfold facts_poison_ok in Hf.
  apply andb_true_iff in Hf as [Hf _]. apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf _]. apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf _]. apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf Har].
  apply andb_true_iff in Hf as [Hf Hc]. apply andb_true_iff in Hf as [_ Hac].
  rewrite forallb_forall in Har, Hc.
  pose proof Hreads as Hu. unfold W9P.reads_rest in Hu. cbv zeta in Hu.
  apply andb_true_iff in Hu as [Hu Hac0].
  apply andb_true_iff in Hu as [Har0 Hc0].
  rewrite forallb_forall in Har0, Hc0, Hac0.
  unfold read_poison_ok.
  repeat (apply andb_true_iff; split).
  - unfold read_constants_ok. rewrite (W3P.P_any_usage F T consts), Hcu.
    reflexivity.
  - rewrite forallb_forall in Hal |- *. intros [[c t] f] Hin.
    specialize (Hal _ Hin). cbv beta iota in Hal |- *.
    destruct (mem_node c (unused_nodes F T)); [ | reflexivity ].
    cbn [negb orb] in Hal |- *.
    exact (W9PP.of_P0 (fun _ => false) F T FF t f
             (W9PP.asked_aias (fun _ => false) F T FF c t f Hin) Hal).
  - apply forallb_forall. intros [[f i] w] Hin.
    specialize (Har _ Hin). cbv beta iota in Har.
    destruct (inb node_nat_node_eq_dec (f, i, w) (f_argument F)) eqn:Ein.
    + exact (Har0 _ (W3P.inb_In _ _ _ Ein)).
    + cbn [orb] in Har.
      destruct (W3P.poison_argument_spec F T _ _ _ Har) as (-> & _ & Hw & _).
      rewrite Hw, orb_true_r. cbn [andb].
      destruct (mem_node w (unused_nodes F T)) eqn:Ew; [ | reflexivity ].
      exfalso. apply mem_node_In in Ew.
      rewrite (W3P.P_has_usage F T w), (W3P.unused_has_usage F T w Ew) in Hw.
      discriminate Hw.
  - apply forallb_forall. intros [[b relation] f] Hin.
    specialize (Hc _ Hin). cbv beta iota in Hc.
    destruct (inb node_field_node_eq_dec (b, relation, f) (f_constructor F))
      eqn:Ein.
    + exact (Hc0 _ (W3P.inb_In _ _ _ Ein)).
    + cbn [orb] in Hc.
      destruct (W3P.poison_constructor_spec (fun _ => false) F T _ _ _ Hc)
        as (_ & _ & _ & Hs & _).
      rewrite Hs, orb_true_r. reflexivity.
  - apply forallb_forall. intros [[t relation] b] Hin.
    exact (Hac0 _ (FlambdaReaperUnboxingRefinesWithinProofs.list_within_In _ _ _
                    Hac _ Hin)).
Qed.

End Poisoned.

(* [plain_analysis_within_read_poisoned_statement] of
   FlambdaReaperUnboxingRefinesWithin12ArgsSpec.v for the tables of the
   schedule. *)
Theorem sched_plain_analysis_within_read_poisoned_gen
    (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (pdc : bool) :
  plain_unit e = true ->
  (∀ id : code_id,
     among id (static_names code_ids_bound e) = true ->
     mem_node (Node_code_id id) cannot_change = true) ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  unit_calls_ok (dropped_reached (traverse_unit flag u e) T) e = true ->
  schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
  s_any_usage (solution_of_tables T) Node_all_constants = true ->
  ∃ r : list (node * node),
    renaming_ok r e = true
    ∧ analysis_within_read (fun _ => false) r
        (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
        (traverse_unit flag u e) T
      = true.
Proof.
  intros Hpu Hcc Hpr Hdr HL Hcu.
  pose proof (W18R.sched_plain_unit_reads_rest flag u e T pdc Hpu Hpr HL)
    as Hreads.
  pose proof (W18.sched_plain_callees_used flag u e T cannot_change pdc Hpu
                Hcc Hpr HL) as Hcal.
  destruct (W10R.plain_unit_facts_rebuilt flag (fun _ => false) u e T
              cannot_change pdc (W12A.APr (traverse_unit flag u e) T)
              (fun _ => true)
              (dropped_reached (traverse_unit flag u e) T)
              (fun en ap Hd _ _ =>
                 W12A.rebuild_arguments_reached _ _ en ap Hd)
              (unit_calls_ok_true _) Hdr Hpu Hcc Hpr (proj2 HL))
    as (r & L1 & L & HF & HF1 & Hk & Hv & Hok).
  exists r. split; [ exact (keys_made_renaming_ok r e Hk) | ].
  pose proof (W6P.aliases_of_callees r _ (traverse_unit flag u e) T Hk Hcal)
    as Hal.
  rewrite HF1 in Hal |- *. rewrite HF in HL, Hreads, Hal, Hok |- *.
  assert (Hfp : facts_poison_ok (fun _ => false) (facts_of_list L) T
                  (rename_facts r (facts_of_list L1)) = true).
  { apply W6P.facts_poison_of_within.
    - exact (facts_within_eq (fun _ => false) T _ L1 L r _ eq_refl
               (check_closed_sound _ _ T (proj2 HL)) Hok).
    - exact (sites_met_poisoned T L1 L r HL Hok Hreads). }
  unfold analysis_within_read. rewrite Hfp, andb_true_r.
  exact (read_poison_any T L1 L r Hreads Hfp Hcu Hal).
Qed.


Section Unused.

Variable T : tables.
Variables L1 L : list fact.
Variable r : list (node * node).

Local Abbreviation F := (facts_of_list L).
Local Abbreviation FF := (rename_facts r (facts_of_list L1)).
Local Abbreviation S := (solution_of_tables T).
Local Abbreviation P := (solution_of_tables (poisoned_tables F T)).
Local Abbreviation U := (unused_nodes F T).
Local Abbreviation AP := (W12A.APu F T).

Hypothesis HL : schedule_solution (fun _ => false) F T.
Hypothesis Hok : ∀ g, g ∈ L1 -> fact_ok S AP (rename_fact r g) L.
Hypothesis Hreads : W9P.reads_rest (fun _ => false) F T = true.
Hypothesis Hfp : facts_poison_ok (fun _ => false) F T FF = true.

Lemma sites_met_unused :
  poison_sites_met (fun _ => false) F T FF = true.
Proof.
  unfold poison_sites_met. apply andb_true_iff. split.
  - exact (W18V.constructor_sites_from T L1 L r AP HL Hok).
  - apply forallb_forall. intros [[x i] y] Hin.
    cbn [rename_facts f_argument] in Hin.
    apply in_map_iff in Hin as ([[f0 i'] w] & Heq & Hin).
    injection Heq as <- <- <-. apply fol_argument in Hin.
    destruct (Hok _ Hin) as [H | (g & Hg & Hp)]; cbn [rename_fact map_fact]
      in *.
    + apply orb_true_iff. left. apply inb_true, fol_argument. exact H.
    + apply orb_true_iff. right.
      destruct (W10P.pois_argument_inv _ _ _ _ _ _ Hp)
        as (Ef & s & -> & [HA | HA]); rewrite Ef.
      * exact (W9P.unused_argument_poison (fun _ => false) F T s i'
                 (renamed r w) (proj2 HL) (proj2 (fol_argument L _ _ _) Hg)
                 HA (unused_argument_call T L Hreads s i' (renamed r w) Hg
                       HA)).
      * unfold poison_args_unused in HA. rewrite forallb_forall in HA.
        specialize (HA _ (proj2 (fol_argument L _ _ _) Hg)).
        cbv beta iota in HA. rewrite node_eqb_refl in HA.
        cbn [negb orb] in HA. apply andb_true_iff in HA as [HA _].
        apply andb_true_iff in HA as [HA _]. exact HA.
Qed.

Lemma field_constant_unused (b : node) (relation : field) :
  (b, relation, consts) ∈ f_constructor FF ->
  s_any_usage S b = true -> s_any_usage S consts = true.
Proof.
  intros Hin Hb.
  pose proof (check_closed_sound _ _ T (proj2 HL)) as HS.
  cbn [rename_facts f_constructor] in Hin.
  apply in_map_iff in Hin as ([[b0 rel'] f0] & Heq & Hin).
  injection Heq as Eb Erel Ef. subst b relation.
  apply fol_constructor in Hin.
  destruct (Hok _ Hin) as [H | (g & Hg & Hp)].
  - cbn [rename_fact map_fact] in H. rewrite Ef in H.
    apply fol_constructor in H.
    exact (any_usage_constructor _ _ _ HS _ rel' consts Hb H eq_refl).
  - cbn [rename_fact map_fact] in Hp. rewrite Ef in Hp.
    inversion Hp as [ | | b' fl s Hs Hsrc Hreal | | ]. subst.
    apply fol_constructor in Hg. exfalso. destruct Hs as [Hs | Hs].
    + pose proof (any_usage_constructor _ _ _ HS _ rel' s Hb Hg eq_refl)
        as Ha.
      rewrite (has_usage_any _ _ _ HS s Ha) in Hs. discriminate Hs.
    + rewrite (field_used_any_usage _ _ _ HS _ rel' s Hg Hb eq_refl) in Hs.
      discriminate Hs.
Qed.

(* A constant given as an argument by [FF] to a call with any source gives
   the constants any usage: no argument is given poison, and the call of
   an argument of the unit has a use. *)

(* A constant given as an argument by [FF] to a call with any source gives
   the constants any usage: an argument of the unit, whose call has a use,
   or an argument given poison, whose node has no use, while any source of
   the call would give it any usage. *)
Lemma argument_constant_unused (i : nat) (w : node) :
  (consts, i, w) ∈ f_argument FF ->
  s_any_source P w = true -> s_any_usage S consts = true.
Proof.
  intros Hin Hw.
  pose proof (check_closed_sound _ _ T (proj2 HL)) as HS.
  cbn [rename_facts f_argument] in Hin.
  apply in_map_iff in Hin as ([[f0 i'] w0] & Heq & Hin).
  injection Heq as Ef Ei Ew. subst i w.
  apply fol_argument in Hin.
  pose proof Hreads as Hu. unfold W9P.reads_rest in Hu. cbv zeta in Hu.
  apply andb_true_iff in Hu as [Hu _].
  apply andb_true_iff in Hu as [Har0 _].
  rewrite forallb_forall in Har0.
  destruct (Hok _ Hin) as [H | (g & Hg & Hp)].
  - cbn [rename_fact map_fact] in H. rewrite Ef in H.
    apply fol_argument in H.
    apply (W3P.P_any_source F T) in Hw as [Hw | Hw].
    + exact (any_usage_argument _ _ _ HS _ i' consts Hw H).
    + specialize (Har0 _ H).
      cbv beta iota in Har0. apply andb_true_iff in Har0 as [_ Har0].
      rewrite (proj2 (mem_node_In _ _) Hw) in Har0. exact Har0.
  - exfalso. cbn [rename_fact map_fact] in Hp.
    destruct (W10P.pois_argument_inv _ _ _ _ _ _ Hp) as (_ & s & -> & HA).
    destruct HA as [HA | HA].
    2: { apply fol_argument in Hg. unfold poison_args_unused in HA.
         rewrite forallb_forall in HA. specialize (HA _ Hg).
         cbv beta iota in HA. rewrite node_eqb_refl in HA.
         cbn [negb orb] in HA. apply andb_true_iff in HA as [HA _].
         apply andb_true_iff in HA as [_ HA]. rewrite Hw in HA.
         discriminate HA. }
    apply fol_argument in Hg.
    apply (W3P.P_any_source F T) in Hw as [Hw | Hw].
    + pose proof (any_usage_argument _ _ _ HS _ i' s Hw Hg) as Ha.
      rewrite (has_usage_any _ _ _ HS s Ha) in HA. discriminate HA.
    + specialize (Har0 _ Hg).
      cbv beta iota in Har0. apply andb_true_iff in Har0 as [_ Har0].
      rewrite (proj2 (mem_node_In _ _) Hw) in Har0. cbn [negb orb] in Har0.
      rewrite (W3P.P_any_usage F T s) in Har0.
      rewrite (has_usage_any _ _ _ HS s Har0) in HA. discriminate HA.
Qed.


Lemma read_of_rest_unused :
  forallb
    (fun '(c, t, f) => negb (mem_node c U) || s_alias P t f)
    (f_alias_if_any_source FF)
  = true ->
  read_poison_ok (fun _ => false) F T FF
  = read_usages_ok (fun _ => false) F T FF.
Proof.
  intros Hal.
  destruct (read_usages_ok (fun _ => false) F T FF) eqn:Eu.
  2: { destruct (read_poison_ok (fun _ => false) F T FF) eqn:Ep;
         [ | reflexivity ].
       rewrite (W9P.usages_of_read _ _ _ _ Ep) in Eu. discriminate Eu. }
  pose proof Hfp as Hf. unfold facts_poison_ok in Hf.
  apply andb_true_iff in Hf as [Hf _]. apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf _]. apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf _]. apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf Har].
  apply andb_true_iff in Hf as [Hf Hc]. apply andb_true_iff in Hf as [_ Hac].
  rewrite forallb_forall in Har, Hc.
  pose proof Hreads as Hu. unfold W9P.reads_rest in Hu. cbv zeta in Hu.
  apply andb_true_iff in Hu as [Hu Hac0].
  apply andb_true_iff in Hu as [Har0 Hc0].
  rewrite forallb_forall in Har0, Hc0, Hac0.
  unfold read_poison_ok.
  repeat (apply andb_true_iff; split).
  - unfold read_constants_ok.
    destruct (s_any_usage P consts) eqn:Ec; [ reflexivity | ].
    cbn [orb]. unfold read_usages_ok in Eu. cbv zeta in Eu.
    rewrite Ec in Eu. cbn [orb] in Eu. rewrite Eu. cbn [andb].
    apply andb_true_iff. split.
    + apply forallb_forall. intros [[b rel] f] Hin. cbv beta iota.
      destruct (node_eqb f consts) eqn:Ef; [ | reflexivity ].
      apply node_eqb_eq in Ef. subst f. cbn [negb orb].
      destruct (s_any_usage P b) eqn:Eb; [ | reflexivity ].
      exfalso. rewrite (W3P.P_any_usage F T consts),
                 (field_constant_unused b rel Hin Eb) in Ec.
      discriminate Ec.
    + apply forallb_forall. intros [[f i] w] Hin. cbv beta iota.
      destruct (node_eqb f consts) eqn:Ef; [ | reflexivity ].
      apply node_eqb_eq in Ef. subst f. cbn [negb orb].
      destruct (s_any_source P w) eqn:Ew; [ | reflexivity ].
      exfalso. rewrite (W3P.P_any_usage F T consts),
                 (argument_constant_unused i w Hin Ew) in Ec.
      discriminate Ec.
  - rewrite forallb_forall in Hal |- *. intros [[c t] f] Hin.
    specialize (Hal _ Hin). cbv beta iota in Hal |- *.
    destruct (mem_node c (unused_nodes F T)); [ | reflexivity ].
    cbn [negb orb] in Hal |- *.
    exact (W9PP.of_P0 (fun _ => false) F T FF t f
             (W9PP.asked_aias (fun _ => false) F T FF c t f Hin) Hal).
  - apply forallb_forall. intros [[f i] w] Hin.
    specialize (Har _ Hin). cbv beta iota in Har.
    destruct (inb node_nat_node_eq_dec (f, i, w) (f_argument F)) eqn:Ein.
    + exact (Har0 _ (W3P.inb_In _ _ _ Ein)).
    + cbn [orb] in Har.
      destruct (W3P.poison_argument_spec F T _ _ _ Har) as (-> & _ & Hw & _).
      rewrite Hw, orb_true_r. cbn [andb].
      destruct (mem_node w (unused_nodes F T)) eqn:Ew; [ | reflexivity ].
      exfalso. apply mem_node_In in Ew.
      rewrite (W3P.P_has_usage F T w), (W3P.unused_has_usage F T w Ew) in Hw.
      discriminate Hw.
  - apply forallb_forall. intros [[b relation] f] Hin.
    specialize (Hc _ Hin). cbv beta iota in Hc.
    destruct (inb node_field_node_eq_dec (b, relation, f) (f_constructor F))
      eqn:Ein.
    + exact (Hc0 _ (W3P.inb_In _ _ _ Ein)).
    + cbn [orb] in Hc.
      destruct (W3P.poison_constructor_spec (fun _ => false) F T _ _ _ Hc)
        as (_ & _ & _ & Hs & _).
      rewrite Hs, orb_true_r. reflexivity.
  - apply forallb_forall. intros [[t relation] b] Hin.
    exact (Hac0 _ (FlambdaReaperUnboxingRefinesWithinProofs.list_within_In _ _ _
                    Hac _ Hin)).
Qed.


End Unused.

(* [plain_read_nonvalue_poisoned_statement] of
   FlambdaReaperUnboxingRefinesWithin12ArgsSpec.v for the tables of the
   schedule. *)
Theorem sched_plain_read_nonvalue_poisoned_gen
    (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (pdc : bool) :
  plain_unit e = true ->
  (∀ id : code_id,
     among id (static_names code_ids_bound e) = true ->
     mem_node (Node_code_id id) cannot_change = true) ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  unit_calls_ok (dropped_unused_reached (traverse_unit flag u e) T) e
  = true ->
  unit_calls_ok callee_not_constant
    (first_rebuild flag u e T cannot_change pdc)
  = true ->
  schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
  nonvalue_unused_ok T e = true ->
  returns_unused_ok (traverse_unit flag u e) T = true ->
  unused_args_no_usages (traverse_unit flag u e) T = true ->
  ∃ r : list (node * node),
    renaming_ok r e = true
    ∧ analysis_within_read (fun _ => false) r
        (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
        (traverse_unit flag u e) T
      = true.
Proof.
  intros Hpu Hcc Hpr Hdr Hcnc HL Hvu Hret Hnu.
  pose proof (W18R.sched_plain_unit_reads_rest flag u e T pdc Hpu Hpr HL)
    as Hreads.
  pose proof (W18.sched_plain_callees_used flag u e T cannot_change pdc Hpu
                Hcc Hpr HL) as Hcal.
  pose proof (W10P.consts_source_unit flag u e Hpu) as Hcs0.
  pose proof (FlambdaReaperUnboxingRefinesClosuresScheduleProofs
                .schedule_used_code_ids flag (fun _ => false) u e T
                W5P.no_local_slots HL) as Hcu.
  assert (E1 : first_rebuild flag u e T cannot_change pdc
               = rebuild_unit (traverse_unit flag u e) (solution_of_tables T)
                   pdc e).
  { unfold first_rebuild, rebuild_unit_cc_from_tables.
    apply FlambdaReaperCallingConventionsProofs.rebuild_unit_cc_unchanged.
    exact Hcc. }
  destruct (W12Sh.rebuilt_good (no_usages T) flag u e (traverse_unit flag u e)
              (solution_of_tables T) pdc callee_not_constant
              (fun ap H => H) Hpu Hvu Hpr)
    as (L1' & HF1' & Hgood).
  { rewrite <- E1. exact Hcnc. }
  destruct (W10R.plain_unit_facts_rebuilt flag (fun _ => false) u e T
              cannot_change pdc (W12A.APu (traverse_unit flag u e) T)
              (fun _ => true)
              (dropped_unused_reached (traverse_unit flag u e) T)
              (fun en ap Hd _ _ =>
                 W12A.rebuild_arguments_unused_reached _ _ en ap Hd)
              (unit_calls_ok_true _) Hdr Hpu Hcc Hpr (proj2 HL))
    as (r & L1 & L & HF & HF1 & Hk & Hv & Hok).
  assert (HE : facts_of_list L1' = facts_of_list L1).
  { rewrite <- HF1', <- HF1, E1. reflexivity. }
  exists r. split; [ exact (keys_made_renaming_ok r e Hk) | ].
  pose proof (W6P.aliases_of_callees r _ (traverse_unit flag u e) T Hk Hcal)
    as Hal.
  rewrite HF1 in Hal |- *.
  rewrite HF in HL, Hreads, Hal, Hret, Hcs0, Hnu, Hok |- *.
  pose proof (check_closed_sound _ _ T (proj2 HL)) as HS.
  assert (Hfp : facts_poison_ok (fun _ => false) (facts_of_list L) T
                  (rename_facts r (facts_of_list L1)) = true).
  { apply W6P.facts_poison_of_within.
    - exact (facts_within_eq (fun _ => false) T _ L1 L r _ eq_refl HS Hok).
    - exact (sites_met_unused T L1 L r HL Hok Hreads). }
  unfold analysis_within_read. rewrite Hfp, andb_true_r.
  rewrite (read_of_rest_unused T L1 L r HL Hok Hreads Hfp Hal).
  unfold read_usages_ok. apply orb_true_iff.
  destruct (s_any_usage (solution_of_tables
                           (poisoned_tables (facts_of_list L) T)) consts)
    eqn:Ec; [ left; reflexivity | right ].
  rewrite (W3P.P_any_usage _ T consts) in Ec.
  assert (Hcs : s_any_source (solution_of_tables T) consts = true)
    by exact (any_source_input _ _ _ HS consts Hcs0).
  assert (HAP : ∀ s i w,
             W12A.APu (facts_of_list L) T s ->
             Fact_argument s i w ∈ L ->
             (s_any_usage (solution_of_tables T) s = false
              ∧ ∀ u0, s_usages (solution_of_tables T) s u0 = false)
             ∨ (∀ b t, (b, i, t) ∈ f_parameter (facts_of_list L) ->
                  (s_usages (solution_of_tables T) b w = true
                   ∧ s_any_usage (solution_of_tables T) b = false)
                  ∨ (s_sources (solution_of_tables T) w b = true
                     ∧ s_any_source
                         (solution_of_tables
                            (poisoned_tables (facts_of_list L) T)) w
                       = false) ->
                  ∀ u0, s_usages (solution_of_tables T) t u0 = false)).
  { intros s i w [Hs | Hs] Hin.
    - left. split.
      + destruct (s_any_usage (solution_of_tables T) s) eqn:E;
          [ | reflexivity ].
        rewrite (has_usage_any _ _ _ HS s E) in Hs. discriminate Hs.
      + intros u0. unfold unused_args_no_usages in Hnu.
        rewrite forallb_forall in Hnu.
        specialize (Hnu _ (proj2 (fol_argument L s i w) Hin)).
        cbv beta iota in Hnu. rewrite Hs in Hnu. cbn [orb] in Hnu.
        rewrite forallb_forall in Hnu.
        destruct (s_usages (solution_of_tables T) s u0) eqn:Eu;
          [ | reflexivity ].
        specialize (Hnu _ (proj1 (mem_pair_In _ _ _) Eu)).
        cbv beta iota in Hnu.
        rewrite node_eqb_refl in Hnu. discriminate Hnu.
    - right. intros b t Hbt Hbw u0.
      unfold poison_args_unused in Hs. rewrite forallb_forall in Hs.
      specialize (Hs _ (proj2 (fol_argument L s i w) Hin)).
      cbv beta iota in Hs. rewrite node_eqb_refl in Hs. cbn [negb orb] in Hs.
      apply andb_true_iff in Hs as [_ Hs]. rewrite forallb_forall in Hs.
      specialize (Hs _ Hbt). cbv beta iota in Hs.
      rewrite Nat.eqb_refl in Hs. cbn [andb] in Hs.
      assert (Hr : ((s_usages (solution_of_tables T) b w
                     && negb (s_any_usage (solution_of_tables T) b))
                    || s_sources (solution_of_tables T) w b) = true).
      { destruct Hbw as [[H1 H2] | [H1 _]];
          [ rewrite H1, H2; reflexivity | rewrite H1, orb_true_r;
                                          reflexivity ]. }
      rewrite Hr in Hs. cbn [negb orb] in Hs. rewrite forallb_forall in Hs.
      destruct (s_usages (solution_of_tables T) t u0) eqn:Eu;
        [ | reflexivity ].
      specialize (Hs _ (proj1 (mem_pair_In _ _ _) Eu)). cbv beta iota in Hs.
      rewrite node_eqb_refl in Hs. discriminate Hs. }
  apply forallb_forall. intros [a u0] Hin. cbv beta iota.
  destruct (mem_node a (read_unused (fun _ => false) (facts_of_list L) T
                          (rename_facts r (facts_of_list L1)))) eqn:Ea;
    [ | reflexivity ].
  cbn [negb orb]. apply mem_node_In in Ea.
  apply (proj1 (W9PP.in_read _ _ _ _ a)) in Ea as [HaU Hask].
  exact (W18N.asked_usages T L1 L1' L r _ HL Hok Hk Hv HE Hgood Hret Hcu Ec
           Hcs HAP a u0 HaU Hask (proj2 (mem_pair_In _ _ _) Hin)).
Qed.
