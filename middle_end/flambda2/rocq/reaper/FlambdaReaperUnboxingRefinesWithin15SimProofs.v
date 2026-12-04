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

(* Steps of the relation of the two runs of
   FlambdaReaperUnboxingRefinesWithin10PoisProofs.v where the first
   rebuild deletes the last parameters of code: the preparation of the
   code, the aliases of the parameters of its body, and a call of known
   arity whose last arguments are deleted. Nothing here needs review.

   The relation renames each node that the run of the first rebuilt unit
   makes to one that the run of the unit makes. The nodes of the deleted
   parameters and results, which the run of the unit alone makes, keep
   the relation ([sim_grow]). Each kept parameter is at the same position
   in both runs, the deleted ones being the last, so that the parameter
   facts of the witness of known arity of the code of the first rebuilt
   unit, and those of its witnesses of unknown arity, where the arity of
   the code cuts the kept parameters as that of the code of the unit cuts
   its parameters (each group the first ones of a group of the other:
   [groups_prefix]), are, renamed, facts of the unit
   ([step_prepare_code_le]). The code dep of the first rebuilt unit is,
   renamed, that of the unit with the last parameters and results left
   out ([cd_le]).

   The arity of [changed_code_metadata], for decisions that keep the first
   parameters ([map Keep ks ++ repeat Delete m]), cuts the groups so
   ([sizes_prefix], [kept_prefix_sizes], [step_prepare_code_kept]); the
   first rebuild of such code, not tupled, is such code
   ([rebuild_code_cc_kept], [step_prepare_code_rebuilt]). The aliases of
   the parameters of its body, the first ones, are, renamed, those of the
   unit ([step_code_params_le]). A call of known arity whose arguments,
   and the nodes its results go to, are the first ones of those of the
   unit is a step ([step_known_widget_le], [step_call_kind_le],
   [step_apply_le], copies of the steps of
   FlambdaReaperUnboxingRefinesWithin10PoisProofs.v with the lists of the
   first rebuilt unit the first ones of those of the unit). *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaMapProofs
  FlambdaReaperGraphSpec FlambdaReaperTraversal
  FlambdaReaperSolution FlambdaReaperSolutionProofs FlambdaReaperRebuild
  FlambdaReaperCallingConventions FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin4SimProofs
  FlambdaReaperUnboxingRefinesWithin10PoisProofs
  FlambdaReaperUnboxingRefinesWithin10SimProofs.
Import ListNotations.

(* ======================================================================== *)
(* Lists                                                                    *)
(* ======================================================================== *)

Lemma fresh_list_add (n m : nat) (a : acc) :
  fresh_list (n + m) a
  = let '(xs, b) := fresh_list n a in
    let '(ys, c) := fresh_list m b in (xs ++ ys, c).
Proof.
  revert a. induction n as [ | n IH]; intros a.
  - cbn [Nat.add fresh_list]. destruct (fresh_list m a). reflexivity.
  - cbn [Nat.add fresh_list]. destruct (fresh a) as [x b].
    cbv beta iota. rewrite IH. destruct (fresh_list n b) as [xs c].
    destruct (fresh_list m c) as [ys d]. reflexivity.
Qed.

Lemma fresh_list_length (n : nat) (a : acc) :
  length (fst (fresh_list n a)) = n.
Proof.
  revert a. induction n as [ | n IH]; intros a; [ reflexivity | ].
  cbn [fresh_list]. destruct (fresh a) as [x b]. specialize (IH b).
  destruct (fresh_list n b) as [xs c]. cbn [fst length] in *.
  rewrite IH. reflexivity.
Qed.

Lemma indexed_firstn_in {A : Type} (n : nat) (l : list A) (i : nat) (x : A) :
  (i, x) ∈ indexed (firstn n l) -> (i, x) ∈ indexed l.
Proof.
  unfold indexed. generalize 0 as s. revert n.
  induction l as [ | y l IH]; intros n s H.
  - rewrite firstn_nil in H. destruct H.
  - destruct n as [ | n]; [ destruct H | ].
    cbn [firstn length seq combine] in H |- *.
    destruct H as [H | H]; [ left; exact H | right; exact (IH n (S s) H) ].
Qed.

(* ======================================================================== *)
(* The relation of the kept nodes                                           *)
(* ======================================================================== *)

(* [l1], renamed, is the first nodes of [l]; it is below the counter. *)
Definition prefix_rel (r : list (node * node)) (k : positive)
    (l1 l : list node) : Prop :=
  map (renamed r) l1 = firstn (length l1) l ∧ all_below k l1.

Lemma prefix_rel_ext (r r' : list (node * node)) (k k' : positive)
    (l1 l : list node) :
  ext r r' k -> (k <= k')%positive -> prefix_rel r k l1 l ->
  prefix_rel r' k' l1 l.
Proof.
  intros He Hk [H1 H2]. split; [ | exact (all_below_mono _ _ _ Hk H2) ].
  rewrite (map_renamed_ext r r' k l1 He H2). exact H1.
Qed.

Lemma in_indexed_prefix (r : list (node * node)) (k : positive)
    (l1 l : list node) (i : nat) (p1 : node) :
  prefix_rel r k l1 l -> (i, p1) ∈ indexed l1 ->
  (i, renamed r p1) ∈ indexed l.
Proof.
  intros [H _] Hin. apply (indexed_firstn_in (length l1)). rewrite <- H.
  exact (indexed_in_map (renamed r) l1 i p1 Hin).
Qed.

(* A group of parameters and its witness. *)
Definition pw_le (r : list (node * node)) (k : positive)
    (p1 p : list node * node) : Prop :=
  prefix_rel r k (fst p1) (fst p) ∧ node_rel r k (snd p1) (snd p).

Lemma pw_le_ext (r r' : list (node * node)) (k k' : positive)
    (p1 p : list node * node) :
  ext r r' k -> (k <= k')%positive -> pw_le r k p1 p -> pw_le r' k' p1 p.
Proof.
  intros He Hk [H1 H2].
  split; [ exact (prefix_rel_ext _ _ _ _ _ _ He Hk H1)
         | exact (node_rel_ext _ _ _ _ _ _ He Hk H2) ].
Qed.

(* Each group of [gs1], by [f], is the first nodes of the group of [gs] at
   its place. *)
Definition groups_prefix (f : node -> node) (gs1 gs : list (list node))
    : Prop :=
  Forall2 (fun g1 g => map f g1 = firstn (length g1) g) gs1 gs.

Lemma groups_prefix_ext (f f' : node -> node) (gs1 gs : list (list node)) :
  (∀ g x, g ∈ gs1 -> x ∈ g -> f' x = f x) ->
  groups_prefix f gs1 gs -> groups_prefix f' gs1 gs.
Proof.
  intros He H. induction H as [ | g1 g gs1 gs Hhd Htl IH]; constructor.
  - rewrite <- Hhd. apply map_ext_in. intros y Hy.
    exact (He g1 y (or_introl eq_refl) Hy).
  - apply IH. intros g' x Hg Hx. exact (He g' x (or_intror Hg) Hx).
Qed.

Lemma forall2_pw_le (r : list (node * node)) (k : positive)
    (gs1 gs : list (list node)) (ws1 ws : list node) :
  groups_prefix (renamed r) gs1 gs ->
  (∀ g x, g ∈ gs1 -> x ∈ g -> below k x) -> all_below k ws1 ->
  map (renamed r) ws1 = ws ->
  Forall2 (pw_le r k) (combine gs1 ws1) (combine gs ws).
Proof.
  intros Hg. revert ws1 ws.
  induction Hg as [ | g1 g gs1 gs Hhd Htl IH]; intros ws1 ws Hb Hw Hm;
    [ constructor | ].
  destruct ws1 as [ | w1 ws1]; [ subst ws; constructor | ].
  cbn [map] in Hm. subst ws. cbn [combine]. constructor.
  - split; cbn [fst snd].
    + split; [ exact Hhd | ]. intros x Hx.
      exact (Hb g1 x (or_introl eq_refl) Hx).
    + split; [ reflexivity | ]. apply Hw. left. reflexivity.
  - apply IH; [ intros g' x H; apply Hb; right; exact H | | reflexivity ].
    intros x Hx. apply Hw. right. exact Hx.
Qed.

(* The code dep [cd1] of the first rebuilt unit, renamed, is [cd] with the
   last parameters and results left out. *)
Definition cd_le (r : list (node * node)) (cd1 cd : code_dep) : Prop :=
  map (renamed r) (cd_params cd1)
  = firstn (length (cd_params cd1)) (cd_params cd)
  ∧ renamed r (cd_my_closure cd1) = cd_my_closure cd
  ∧ map (renamed r) (cd_return cd1)
    = firstn (length (cd_return cd1)) (cd_return cd)
  ∧ renamed r (cd_exn cd1) = cd_exn cd
  ∧ renamed r (cd_known_arity_call_witness cd1)
    = cd_known_arity_call_witness cd
  ∧ map (renamed r) (cd_unknown_arity_call_witnesses cd1)
    = cd_unknown_arity_call_witnesses cd.

(* ======================================================================== *)
(* The steps                                                                *)
(* ======================================================================== *)

Section PrepareLe.

Variable sol : solution.
Variable AP : node -> Prop.
(* The code deps of the two runs before the code is added. *)
Variables X1 X : finite_map code_dep.

Local Abbreviation sim := (sim sol AP X1 X).
Local Abbreviation stepped := (stepped sol AP X1 X).

(* The run of the unit makes [n] nodes, that of the first rebuilt unit the
   first [n1] of them. *)
Lemma step_fresh_list_le (n1 n : nat) (r : list (node * node))
    (a1 a a1' a' : acc) (xs1 xs : list node) :
  (n1 <= n)%nat ->
  sim r a1 a -> fresh_list n1 a1 = (xs1, a1') -> fresh_list n a = (xs, a') ->
  ∃ r', stepped r a1 r' a1' a' ∧ prefix_rel r' (acc_next a1') xs1 xs.
Proof.
  intros Hle Hs E1 E.
  replace n with (n1 + (n - n1))%nat in E by lia.
  rewrite fresh_list_add in E.
  destruct (fresh_list n1 a) as [ys b] eqn:G.
  destruct (fresh_list (n - n1) b) as [zs c] eqn:G'.
  injection E as <- <-.
  destruct (step_fresh_list sol AP X1 X n1 r a1 a a1' b xs1 ys Hs E1 G)
    as (r' & Hst & Hm & Hb).
  exists r'. split.
  - apply (stepped_grow sol AP X1 X r r' a1 a1' b c Hst).
    pose proof (keeps_fresh_list (n - n1) b) as K. rewrite G' in K.
    exact (proj1 K).
  - split; [ | exact Hb ].
    assert (Hl : length ys = n1).
    { pose proof (fresh_list_length n1 a) as L. rewrite G in L. exact L. }
    assert (Hl1 : length xs1 = n1).
    { pose proof (fresh_list_length n1 a1) as L. rewrite E1 in L. exact L. }
    rewrite Hm, Hl1, <- Hl, firstn_app, Nat.sub_diag, firstn_O, app_nil_r,
      firstn_all.
    reflexivity.
Qed.

Lemma step_known_witness_le (r : list (node * node)) (a1 a a1' a' : acc)
    (id : code_id) (ps1 ps rs1 rs : list node) (x1 x w1 w : node) :
  sim r a1 a -> prefix_rel r (acc_next a1) ps1 ps ->
  prefix_rel r (acc_next a1) rs1 rs -> node_rel r (acc_next a1) x1 x ->
  create_known_arity_call_witness id ps1 rs1 x1 a1 = (w1, a1') ->
  create_known_arity_call_witness id ps rs x a = (w, a') ->
  ∃ r', stepped r a1 r' a1' a' ∧ node_rel r' (acc_next a1') w1 w.
Proof.
  intros Hs Hp Hr Hx E1 E.
  unfold create_known_arity_call_witness in E1, E.
  destruct (fresh a1) as [v1 b1] eqn:F1, (fresh a) as [v b] eqn:F0.
  injection E1 as <- <-. injection E as <- <-.
  destruct (step_fresh sol AP X1 X r a1 a b1 b v1 v Hs F1 F0)
    as (r1 & (Hs1 & He1 & Hk1) & Hv & Hbv).
  pose proof (sim_keys _ _ _ _ _ _ _ Hs1) as Hkeys.
  pose proof (prefix_rel_ext _ _ _ _ _ _ He1 Hk1 Hp) as Pp.
  pose proof (prefix_rel_ext _ _ _ _ _ _ He1 Hk1 Hr) as Pr.
  destruct (node_rel_ext _ _ _ _ _ _ He1 Hk1 Hx) as [Rx Bx].
  exists r1. split; [ | split; [ exact Hv | exact Hbv ] ].
  split; [ | split; [ exact He1 | exact Hk1 ] ].
  apply (sim_add_in sol AP X1 X); [ exact Hs1 | ]. intros g Hg.
  apply in_app_or in Hg as [Hg | Hg]; [ | apply in_app_or in Hg as [Hg | Hg] ].
  - apply in_map_iff in Hg as ([i p1] & <- & Hin). split.
    + apply in_or_app. left. apply in_map_iff. exists (i, renamed r1 p1).
      cbn [rename_fact map_fact]. rewrite Hv.
      split; [ reflexivity | exact (in_indexed_prefix _ _ _ _ _ _ Pp Hin) ].
    + intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]];
        [ exact Hbv | exact (below_indexed _ _ _ _ (proj2 Pp) Hin) ].
  - apply in_map_iff in Hg as ([i p1] & <- & Hin). split.
    + apply in_or_app. right. apply in_or_app. left. apply in_map_iff.
      exists (i, renamed r1 p1). cbn [rename_fact map_fact]. rewrite Hv.
      split; [ reflexivity | exact (in_indexed_prefix _ _ _ _ _ _ Pr Hin) ].
    + intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]];
        [ exact Hbv | exact (below_indexed _ _ _ _ (proj2 Pr) Hin) ].
  - destruct Hg as [<- | [<- | []]]; split.
    + apply in_or_app. right. apply in_or_app. right.
      cbn [rename_fact map_fact]. rewrite Hv, Rx. left. reflexivity.
    + intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]];
        [ exact Hbv | exact Bx ].
    + apply in_or_app. right. apply in_or_app. right.
      cbn [rename_fact map_fact]. rewrite Hv, renamed_code_id' by exact Hkeys.
      right. left. reflexivity.
    + intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]];
        [ exact Hbv | exact I ].
Qed.

Lemma step_witness_deps_le (id : code_id) (rs1 rs : list node) (x1 x : node) :
  ∀ (pw1 pw : list (list node * node)) (r : list (node * node))
    (a1 a : acc),
    sim r a1 a -> Forall2 (pw_le r (acc_next a1)) pw1 pw ->
    prefix_rel r (acc_next a1) rs1 rs -> node_rel r (acc_next a1) x1 x ->
    ∃ r', stepped r a1 r' (unknown_arity_witness_deps id rs1 x1 pw1 a1)
            (unknown_arity_witness_deps id rs x pw a).
Proof.
  induction pw1 as [ | [f1 w1] rest1 IH];
    intros pw r a1 a Hs Hpw Hr Hx; inversion Hpw as [ | p1 p q1 q Hp Hq ];
    subst.
  - exists r. apply stepped_refl. exact Hs.
  - destruct p as [f w]. destruct Hp as [Pf [Rw Bw]].
    pose proof (proj2 Pf) as Bf. cbn [fst snd] in *.
    pose proof (sim_keys _ _ _ _ _ _ _ Hs) as Hkeys.
    cbn [unknown_arity_witness_deps].
    assert (Hs1 : sim r
      (add_facts (map (fun '(i, p) => Fact_parameter w1 i p) (indexed f1)
                  ++ [Fact_constructor w1 Field_code_id_of_call_witness
                        (Node_code_id id)]) a1)
      (add_facts (map (fun '(i, p) => Fact_parameter w i p) (indexed f)
                  ++ [Fact_constructor w Field_code_id_of_call_witness
                        (Node_code_id id)]) a)).
    { apply (sim_add_in sol AP X1 X); [ exact Hs | ]. intros g Hg.
      apply in_app_or in Hg as [Hg | Hg].
      - apply in_map_iff in Hg as ([i p1] & <- & Hin). split.
        + apply in_or_app. left. apply in_map_iff. exists (i, renamed r p1).
          cbn [rename_fact map_fact]. rewrite Rw.
          split; [ reflexivity | exact (in_indexed_prefix _ _ _ _ _ _ Pf Hin) ].
        + intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]];
            [ exact Bw | exact (below_indexed _ _ _ _ Bf Hin) ].
      - destruct Hg as [<- | []]. split.
        + apply in_or_app. right. cbn [rename_fact map_fact].
          rewrite Rw, renamed_code_id' by exact Hkeys. left. reflexivity.
        + intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]];
            [ exact Bw | exact I ]. }
    destruct rest1 as [ | [f1' nw1] rest1'];
      inversion Hq as [ | p1' p' q1' q' Hp' Hq' ].
    + exists r. apply stepped_same; [ | cbn; lia ].
      apply (sim_add_in sol AP X1 X); [ exact Hs1 | ]. intros g Hg.
      destruct Hg as [<- | Hg].
      * split; [ left; cbn [rename_fact map_fact]; rewrite Rw, (proj1 Hx);
                 reflexivity | ].
        intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]];
          [ exact Bw | exact (proj2 Hx) ].
      * apply in_map_iff in Hg as ([i p1] & <- & Hin). split.
        -- right. apply in_map_iff. exists (i, renamed r p1).
           cbn [rename_fact map_fact]. rewrite Rw.
           split; [ reflexivity
                  | exact (in_indexed_prefix _ _ _ _ _ _ Hr Hin) ].
        -- intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]];
             [ exact Bw | exact (below_indexed _ _ _ _ (proj2 Hr) Hin) ].
    + destruct p' as [f' nw]. destruct Hp' as [Hf' [Rnw Bnw]].
      cbn [fst snd] in *.
      match goal with
      | |- context [ let '(_, _) := fresh ?b1 in _ ] =>
        destruct (fresh b1) as [v1 c1] eqn:F1
      end.
      match goal with
      | |- context [ let '(_, _) := fresh ?b in _ ] =>
        destruct (fresh b) as [v c] eqn:F0
      end.
      destruct (step_fresh sol AP X1 X r _ _ c1 c v1 v Hs1 F1 F0)
        as (r1 & (Hs2 & He1 & Hk1) & Hv & Hbv).
      cbn [acc_next add_facts] in Hk1, He1.
      pose proof (sim_keys _ _ _ _ _ _ _ Hs2) as Hkeys1.
      assert (Rw1 : renamed r1 w1 = w) by (rewrite (He1 _ Bw); exact Rw).
      assert (Rnw1 : renamed r1 nw1 = nw) by (rewrite (He1 _ Bnw); exact Rnw).
      assert (Bw1 : below (acc_next c1) w1) by exact (below_mono _ _ _ Hk1 Bw).
      assert (Bnw1 : below (acc_next c1) nw1)
        by exact (below_mono _ _ _ Hk1 Bnw).
      set (d1 := add_facts _ c1). set (d := add_facts _ c).
      assert (Hs3 : sim r1 d1 d).
      { apply (sim_add_in sol AP X1 X); [ exact Hs2 | ]. intros g Hg.
        destruct Hg as [<- | [<- | []]]; (split;
          [ cbn [rename_fact map_fact]; rewrite ?Rw1, ?Hv, ?Rnw1; cbn; auto
          | ]); intros n Hn; cbn in Hn; destruct Hn as [<- | [<- | []]];
          first [ exact Bw1 | exact Hbv | exact Bnw1 ]. }
      destruct (IH ((f', nw) :: q') r1 d1 d Hs3) as (r2 & S2).
      * constructor.
        -- split; [ exact (prefix_rel_ext r r1 _ _ _ _ He1 Hk1 Hf')
                  | split; assumption ].
        -- eapply Forall2_impl; [ | exact Hq' ].
           intros p1 p Hpp. exact (pw_le_ext r r1 _ _ _ _ He1 Hk1 Hpp).
      * exact (prefix_rel_ext _ _ _ _ _ _ He1 Hk1 Hr).
      * exact (node_rel_ext _ _ _ _ _ _ He1 Hk1 Hx).
      * exists r2. eapply stepped_trans; [ | exact S2 ].
        split; [ exact Hs3 | split; [ exact He1 | exact Hk1 ] ].
Qed.


Lemma step_non_tupled_witnesses_le (r : list (node * node))
    (a1 a a1' a' : acc) (id : code_id) (arity1 arity : arity)
    (ps1 ps rs1 rs : list node) (x1 x : node) (ws1 ws : list node) :
  sim r a1 a -> prefix_rel r (acc_next a1) ps1 ps ->
  groups_prefix (renamed r)
    (at_least_one_group (group_by_parameter arity1 ps1))
    (at_least_one_group (group_by_parameter arity ps)) ->
  prefix_rel r (acc_next a1) rs1 rs -> node_rel r (acc_next a1) x1 x ->
  create_unknown_arity_non_tupled_call_witnesses id arity1 ps1 rs1 x1 a1
  = (ws1, a1') ->
  create_unknown_arity_non_tupled_call_witnesses id arity ps rs x a
  = (ws, a') ->
  ∃ r', stepped r a1 r' a1' a' ∧ nodes_rel r' (acc_next a1') ws1 ws.
Proof.
  intros Hs [_ Bp] Hg Hr Hx E1 E.
  unfold create_unknown_arity_non_tupled_call_witnesses in E1, E.
  set (gs1 := at_least_one_group (group_by_parameter arity1 ps1)) in *.
  set (gs := at_least_one_group (group_by_parameter arity ps)) in *.
  assert (Hlen : length gs = length gs1)
    by exact (eq_sym (Forall2_length Hg)).
  rewrite Hlen in E.
  destruct (fresh_list (length gs1) a1) as [vs1 b1] eqn:G1.
  destruct (fresh_list (length gs1) a) as [vs b] eqn:G0.
  injection E1 as <- <-. injection E as <- <-.
  destruct (step_fresh_list sol AP X1 X (length gs1) r a1 a b1 b vs1 vs Hs G1
              G0)
    as (r1 & (Hs1 & He1 & Hk1) & Hv & Hbv).
  assert (Hg1 : groups_prefix (renamed r1) gs1 gs).
  { apply (groups_prefix_ext (renamed r)); [ | exact Hg ].
    intros g y Hgi Hy. apply He1. apply Bp.
    exact (groups_in arity1 ps1 g y Hgi Hy). }
  destruct (step_witness_deps_le id rs1 rs x1 x (combine gs1 vs1)
              (combine gs vs) r1 b1 b Hs1)
    as (r2 & (Hs2 & He2 & Hk2)).
  - apply forall2_pw_le; [ exact Hg1 | | exact Hbv | exact Hv ].
    intros g y Hgi Hy. apply (below_mono (acc_next a1)); [ exact Hk1 | ].
    apply Bp. exact (groups_in arity1 ps1 g y Hgi Hy).
  - exact (prefix_rel_ext _ _ _ _ _ _ He1 Hk1 Hr).
  - exact (node_rel_ext _ _ _ _ _ _ He1 Hk1 Hx).
  - exists r2. split; [ split; [ exact Hs2 | split; [ | lia ] ] | ].
    + exact (ext_trans _ _ _ _ _ Hk1 He1 He2).
    + exact (nodes_rel_ext _ _ _ _ _ _ He2 Hk2 (conj Hv Hbv)).
Qed.

(* The code [c1] of the first rebuilt unit, not tupled, has the first
   parameters and the first results of the code [c] of the unit, not
   tupled, and its arity cuts any list of its parameters as that of [c]
   cuts a list of which it is the first nodes, each group the first nodes
   of a group. Both runs prepare their code: the one of the unit makes the
   nodes of the parameters and results deleted, alone. *)
Lemma step_prepare_code_le (r : list (node * node)) (a1 a : acc)
    (id : code_id) (c1 c : code) :
  sim r a1 a ->
  code_is_tupled c1 = false -> code_is_tupled c = false ->
  (length (code_result_kinds c1) <= length (code_result_kinds c))%nat ->
  (length (code_params_kinds c1) <= length (code_params_kinds c))%nat ->
  (∀ (f : node -> node) (l1 l : list node),
     length l1 = length (code_params_kinds c1) ->
     length l = length (code_params_kinds c) ->
     map f l1 = firstn (length l1) l ->
     groups_prefix f
       (at_least_one_group (group_by_parameter (code_params_arity c1) l1))
       (at_least_one_group (group_by_parameter (code_params_arity c) l))) ->
  ∃ r' b1 b cd1 cd,
    prepare_code id c1 a1 = add_code_dep id cd1 b1
    ∧ prepare_code id c a = add_code_dep id cd b
    ∧ stepped r a1 r' b1 b ∧ all_below (acc_next b1) (cd_nodes cd1)
    ∧ cd_le r' cd1 cd.
Proof.
  intros Hs Ht1 Ht Hres Hpar Hgr. unfold prepare_code. rewrite Ht1, Ht.
  destruct (fresh_list (length (code_result_kinds c1)) a1) as [rs1 b1] eqn:G1,
    (fresh_list (length (code_result_kinds c)) a) as [rs b] eqn:G0.
  destruct (step_fresh_list_le _ _ r a1 a b1 b rs1 rs Hres Hs G1 G0)
    as (r1 & S1 & Hrs).
  destruct (fresh b1) as [x1 e1] eqn:F1, (fresh b) as [x e0] eqn:F0.
  destruct (step_fresh sol AP X1 X r1 b1 b e1 e0 x1 x (proj1 S1) F1 F0)
    as (r2 & S2 & Hx & Hbx).
  destruct (fresh e1) as [m1 d1] eqn:H1, (fresh e0) as [m d] eqn:H0.
  destruct (step_fresh sol AP X1 X r2 e1 e0 d1 d m1 m (proj1 S2) H1 H0)
    as (r3 & S3 & Hm & Hbm).
  destruct (fresh_list (length (code_params_kinds c1)) d1) as [ps1 f1] eqn:J1,
    (fresh_list (length (code_params_kinds c)) d) as [ps f0] eqn:J0.
  destruct (step_fresh_list_le _ _ r3 d1 d f1 f0 ps1 ps Hpar (proj1 S3) J1 J0)
    as (r4 & S4 & Hps).
  assert (Lps1 : length ps1 = length (code_params_kinds c1)).
  { pose proof (fresh_list_length (length (code_params_kinds c1)) d1) as L.
    rewrite J1 in L. exact L. }
  assert (Lps : length ps = length (code_params_kinds c)).
  { pose proof (fresh_list_length (length (code_params_kinds c)) d) as L.
    rewrite J0 in L. exact L. }
  pose proof (stepped_trans _ _ _ _ _ _ _ _ _ _ _ _ S1 S2) as S12.
  pose proof (stepped_trans _ _ _ _ _ _ _ _ _ _ _ _ S12 S3) as S13.
  destruct S2 as (_ & He2 & Hk2). destruct S3 as (_ & He3 & Hk3).
  destruct S4 as (Hs4 & He4 & Hk4).
  destruct S1 as (_ & He1 & Hk1).
  assert (Nrs : prefix_rel r4 (acc_next f1) rs1 rs).
  { apply (prefix_rel_ext r1 r4 (acc_next b1)); [ | lia | exact Hrs ].
    exact (ext_trans r1 r3 r4 (acc_next b1) (acc_next d1) ltac:(lia)
             (ext_trans _ _ _ _ _ Hk2 He2 He3) He4). }
  assert (Nx : node_rel r4 (acc_next f1) x1 x).
  { apply (node_rel_ext r2 r4 (acc_next e1)); [ | lia | split; auto ].
    exact (ext_trans _ _ _ _ _ Hk3 He3 He4). }
  assert (Nm : node_rel r4 (acc_next f1) m1 m).
  { apply (node_rel_ext r3 r4 (acc_next d1)); [ exact He4 | lia
                                              | split; auto ]. }
  destruct (create_known_arity_call_witness id ps1 rs1 x1 f1) as [k1 g1]
    eqn:K1.
  destruct (create_known_arity_call_witness id ps rs x f0) as [k g0] eqn:K0.
  destruct (step_known_witness_le r4 f1 f0 g1 g0 id ps1 ps rs1 rs x1 x k1 k
              Hs4 Hps Nrs Nx K1 K0) as (r5 & (Hs5 & He5 & Hk5) & Nk).
  pose proof (prefix_rel_ext _ _ _ _ _ _ He5 Hk5 Hps) as Hps5.
  destruct (create_unknown_arity_call_witnesses id false
              (code_params_arity c1) ps1 rs1 x1 g1) as [us1 h1] eqn:U1.
  destruct (create_unknown_arity_call_witnesses id false
              (code_params_arity c) ps rs x g0) as [us h0] eqn:U0.
  destruct (step_non_tupled_witnesses_le r5 g1 g0 h1 h0 id
              (code_params_arity c1) (code_params_arity c) ps1 ps rs1 rs x1 x
              us1 us Hs5 Hps5
              (Hgr (renamed r5) ps1 ps Lps1 Lps (proj1 Hps5))
              (prefix_rel_ext _ _ _ _ _ _ He5 Hk5 Nrs)
              (node_rel_ext _ _ _ _ _ _ He5 Hk5 Nx) U1 U0)
    as (r6 & (Hs6 & He6 & Hk6) & Nus).
  pose proof (sim_keys _ _ _ _ _ _ _ Hs6) as Hkeys.
  exists r6, (add_fact (Fact_any_source (Node_code_id id)) h1),
    (add_fact (Fact_any_source (Node_code_id id)) h0),
    {| cd_params := ps1; cd_my_closure := m1; cd_return := rs1;
       cd_exn := x1; cd_known_arity_call_witness := k1;
       cd_unknown_arity_call_witnesses := us1 |},
    {| cd_params := ps; cd_my_closure := m; cd_return := rs;
       cd_exn := x; cd_known_arity_call_witness := k;
       cd_unknown_arity_call_witnesses := us |}.
  assert (He46 : ext r4 r6 (acc_next f1)) by
    exact (ext_trans _ _ _ _ _ Hk5 He5 He6).
  split; [ reflexivity | split; [ reflexivity | split; [ | split ] ] ].
  - split; [ | split ].
    + apply (sim_add_in sol AP X1 X); [ exact Hs6 | ]. intros g0' [<- | []].
      split; [ left; cbn [rename_fact map_fact];
               rewrite renamed_code_id' by exact Hkeys; reflexivity | ].
      intros n Hn. cbn in Hn. destruct Hn as [<- | []]. exact I.
    + exact (ext_trans _ _ _ _ _ (proj2 (proj2 S13)) (proj1 (proj2 S13))
               (ext_trans _ _ _ _ _ Hk4 He4 He46)).
    + cbn. lia.
  - cbn [acc_next add_fact add_facts]. unfold cd_nodes.
    cbn [cd_params cd_my_closure cd_return cd_exn
         cd_known_arity_call_witness cd_unknown_arity_call_witnesses].
    apply all_below_app. split; [ | apply all_below_cons; split;
      [ | apply all_below_app; split; [ | apply all_below_cons; split;
        [ | apply all_below_cons; split ] ] ] ].
    + apply (all_below_mono (acc_next f1)); [ lia | exact (proj2 Hps) ].
    + apply (below_mono (acc_next d1)); [ lia | exact Hbm ].
    + apply (all_below_mono (acc_next b1)); [ lia | exact (proj2 Hrs) ].
    + apply (below_mono (acc_next e1)); [ lia | exact Hbx ].
    + apply (below_mono (acc_next g1)); [ lia | exact (proj2 Nk) ].
    + exact (proj2 Nus).
  - unfold cd_le.
    cbn [cd_params cd_my_closure cd_return cd_exn
         cd_known_arity_call_witness cd_unknown_arity_call_witnesses].
    destruct (prefix_rel_ext _ _ _ _ _ _ He46 (Pos.le_refl _) Hps)
      as [Rps _].
    destruct (prefix_rel_ext _ _ _ _ _ _ He46 (Pos.le_refl _) Nrs)
      as [Rrs _].
    destruct (node_rel_ext _ _ _ _ _ _ He46 (Pos.le_refl _) Nx) as [Rx _].
    destruct (node_rel_ext _ _ _ _ _ _ He46 (Pos.le_refl _) Nm) as [Rm _].
    destruct (node_rel_ext _ _ _ _ _ _ He6 Hk6 Nk) as [Rk _].
    destruct Nus as [Rus _].
    repeat split; assumption.
Qed.

End PrepareLe.

(* ======================================================================== *)
(* Calls whose last arguments the rebuild deletes                           *)
(* ======================================================================== *)

Lemma simple_symbols_firstn (n : nat) (l : list simple) :
  incl (simple_symbols (firstn n l)) (simple_symbols l).
Proof.
  intros x Hx. rewrite <- (firstn_skipn n l). unfold simple_symbols in *.
  rewrite flat_map_app. apply in_or_app. left. exact Hx.
Qed.

Section CallsLe.

Variable sol : solution.
Variable AP : node -> Prop.
Variables cds1 cds : finite_map code_dep.

Local Abbreviation sim := (sim sol AP cds1 cds).
Local Abbreviation stepped := (stepped sol AP cds1 cds).

(* The steps of FlambdaReaperUnboxingRefinesWithin10PoisProofs.v for a call
   of known arity whose arguments, and the nodes its results go to, are
   in the first rebuilt unit the first ones of those of the unit. *)
Lemma step_known_widget_le (r : list (node * node)) (a1 a a1' a' : acc)
    (env1 env : traverse_env) (ap1 ap : apply_expr) (ret1 ret : list node)
    (exn1 exn w1 w : node) :
  sim r a1 a -> env_current_code_id env1 = env_current_code_id env ->
  Forall2 (arg_le AP) (ap_args ap1)
    (firstn (length (ap_args ap1)) (ap_args ap)) ->
  map (renamed r) ret1 = firstn (length ret1) ret ->
  all_below (acc_next a1) ret1 ->
  renamed r exn1 = exn -> below (acc_next a1) exn1 ->
  make_known_arity_apply_widget env1 ap1 ret1 exn1 a1 = (w1, a1') ->
  make_known_arity_apply_widget env ap ret exn a = (w, a') ->
  ∃ r', stepped r a1 r' a1' a' ∧ renamed r' w1 = w
        ∧ below (acc_next a1') w1.
Proof.
  intros Hs Hc Hargs Hret Hbret Hexn Hbexn E1 E.
  unfold make_known_arity_apply_widget in E1, E.
  destruct (fresh a1) as [wit1 b1] eqn:F1, (fresh a) as [wit b] eqn:F0.
  destruct (fresh b1) as [cal1 c1] eqn:G1, (fresh b) as [cal c] eqn:G0.
  destruct (fresh c1) as [an1 d1] eqn:H1, (fresh c) as [an d] eqn:H0.
  injection E1 as <- <-. injection E as <- <-.
  destruct (step_fresh sol AP cds1 cds r a1 a b1 b wit1 wit Hs F1 F0)
    as (r1 & S1 & Hw1 & Hb1).
  destruct (step_fresh sol AP cds1 cds r1 b1 b c1 c cal1 cal (proj1 S1)
              G1 G0)
    as (r2 & S2 & Hw2 & Hb2).
  destruct (step_fresh sol AP cds1 cds r2 c1 c d1 d an1 an (proj1 S2)
              H1 H0)
    as (r3 & S3 & Hw3 & Hb3).
  pose proof (stepped_trans _ _ _ _ _ _ _ _ _ _ _ _ S1 S2) as S12.
  pose proof (stepped_trans _ _ _ _ _ _ _ _ _ _ _ _ S12 S3) as S.
  destruct S as (Hs3 & He & Hk).
  destruct S2 as (_ & He2 & Hk2). destruct S3 as (_ & He3 & Hk3).
  pose proof (sim_keys _ _ _ _ _ _ _ Hs3) as Hkeys.
  (* The nodes, renamed by [r3]. *)
  assert (Rw : renamed r3 wit1 = wit).
  { rewrite (He3 _ (below_mono _ _ _ Hk2 Hb1)), (He2 _ Hb1). exact Hw1. }
  assert (Rc : renamed r3 cal1 = cal).
  { rewrite (He3 _ Hb2). exact Hw2. }
  assert (Rret : map (renamed r3) ret1 = firstn (length ret1) ret).
  { rewrite (map_renamed_ext r r3 _ ret1 He Hbret). exact Hret. }
  assert (Rexn : renamed r3 exn1 = exn).
  { rewrite (He _ Hbexn). exact Hexn. }
  assert (Bk : (acc_next a1 <= acc_next d1)%positive) by lia.
  exists r3. split; [ | split; [ exact Hw3 | ] ].
  - split; [ | split; [ exact He | ] ].
    + apply step_cond_alias; [ | exact Hc | exact Hw3 | exact Rw | | ].
      * apply sim_add.
        -- apply sim_notes; [ exact Hs3 | ].
           eapply incl_tran; [ | apply simple_symbols_firstn ].
           apply (symbols_forall2 (arg_le AP));
             [ apply (arg_le_symbols AP) | exact Hargs ].
        -- intros g Hg.
           destruct (note_simples_fields (ap_args ap1) d1) as (Hn & _).
           rewrite Hn.
           apply in_app_or in Hg as [Hg | Hg];
             [ | apply in_app_or in Hg as [Hg | Hg] ].
           ++ apply in_map_iff in Hg as ([i s1] & <- & Hin).
              destruct (indexed_forall2 _ _ _ _ _ Hargs Hin)
                as (s & Hs' & Hle).
              apply indexed_firstn_in in Hs'.
              split.
              ** apply (argument_fact_ok sol AP r3 s1 s i wit1 wit); auto.
                 apply in_or_app. left. apply in_map_iff.
                 exists (i, s). split; [ reflexivity | exact Hs' ].
              ** intros x Hx. cbn in Hx.
                 destruct Hx as [<- | [<- | []]];
                   [ destruct s1; cbn; auto | ].
                 apply (below_mono (acc_next b1)); [ lia | exact Hb1 ].
           ++ apply in_map_iff in Hg as ([i x1] & <- & Hin). split.
              ** apply fact_ok_here. apply in_or_app. right. apply in_or_app.
                 left. cbn [rename_fact map_fact]. rewrite Rw.
                 apply in_map_iff. exists (i, renamed r3 x1).
                 split; [ reflexivity | ].
                 apply (indexed_firstn_in (length ret1)). rewrite <- Rret.
                 exact (indexed_in_map (renamed r3) ret1 i x1 Hin).
              ** intros x Hx. cbn in Hx. destruct Hx as [<- | [<- | []]].
                 --- apply (below_mono (acc_next a1)); [ lia | ].
                     apply Hbret. exact (indexed_in _ _ _ _ Hin).
                 --- apply (below_mono (acc_next b1)); [ lia | exact Hb1 ].
           ++ assert (Bw : below (acc_next d1) wit1)
                by (apply (below_mono (acc_next b1)); [ lia | exact Hb1 ]).
              assert (Bc : below (acc_next d1) cal1)
                by (apply (below_mono (acc_next c1)); [ lia | exact Hb2 ]).
              destruct Hg as [<- | [<- | [<- | []]]];
                (split; [ apply fact_ok_here; apply in_or_app; right;
                          apply in_or_app; right; cbn [rename_fact map_fact];
                          rewrite ?Rw, ?Rc, ?Rexn; cbn; auto | ]);
                intros x Hx; cbn in Hx; intuition (subst; auto).
              apply (below_mono (acc_next a1)); [ lia | exact Hbexn ].
      * apply (below_mono (acc_next d1));
          [ cbn; rewrite acc_next_note_simples; lia | exact Hb3 ].
      * apply (below_mono (acc_next b1));
          [ cbn; rewrite acc_next_note_simples; lia | exact Hb1 ].
    + rewrite acc_next_cond_alias. cbn. rewrite acc_next_note_simples. lia.
  - rewrite acc_next_cond_alias. cbn. rewrite acc_next_note_simples.
    exact Hb3.
Qed.

Lemma step_call_kind_le (r : list (node * node)) (a1 a : acc)
    (env1 env : traverse_env) (ap1 ap : apply_expr) (ret1 ret : list node)
    (exn1 exn : node) :
  sim r a1 a -> env_current_code_id env1 = env_current_code_id env ->
  env_should_preserve_direct_calls env1 = env_should_preserve_direct_calls env
  -> env_unit_code_ids env1 = env_unit_code_ids env ->
  ap_callee ap1 = ap_callee ap ->
  ap_call_kind ap1 <> Indirect_unknown_arity ->
  Forall2 (arg_le AP) (ap_args ap1)
    (firstn (length (ap_args ap1)) (ap_args ap)) ->
  map (renamed r) ret1 = firstn (length ret1) ret ->
  all_below (acc_next a1) ret1 ->
  renamed r exn1 = exn -> below (acc_next a1) exn1 ->
  ck_rel cds1 cds (env_should_preserve_direct_calls env)
    (env_unit_code_ids env)
    (ap_call_kind ap1) (ap_call_kind ap) ->
  ∃ r', stepped r a1 r' (traverse_call_kind env1 ap1 exn1 ret1 a1)
          (traverse_call_kind env ap exn ret a).
Proof.
  intros Hs Hc Hp Hu Hcal Hnu Hargs Hret Hbret Hexn Hbexn Hck.
  unfold traverse_call_kind. rewrite Hcal, Hp, Hu.
  set (closure := node_of_simple (ap_callee ap)).
  pose proof (sim_note _ _ _ _ r a1 a (ap_callee ap) (ap_callee ap) Hs
                (incl_refl _)) as Hs0.
  set (b1 := note_simple (ap_callee ap) a1) in *.
  set (b := note_simple (ap_callee ap) a) in *.
  assert (Hb1 : acc_next b1 = acc_next a1)
    by (unfold b1; destruct (ap_callee ap); reflexivity).
  rewrite <- Hb1 in Hbret, Hbexn.
  (* The widget of known arity and the accessor of the closure. *)
  assert (Known : ∀ (k : closure_entry_point),
    ∃ r1 w1 w c1 c,
      make_known_arity_apply_widget env1 ap1 ret1 exn1 b1 = (w1, c1)
      ∧ make_known_arity_apply_widget env ap ret exn b = (w, c)
      ∧ stepped r b1 r1
          (add_fact (Fact_accessor w1 (Field_call_witness k) closure) c1)
          (add_fact (Fact_accessor w (Field_call_witness k) closure) c)
      ∧ renamed r1 w1 = w ∧ below (acc_next c1) w1).
  { intros k.
    destruct (make_known_arity_apply_widget env1 ap1 ret1 exn1 b1)
      as [w1 c1] eqn:K1.
    destruct (make_known_arity_apply_widget env ap ret exn b) as [w c] eqn:K0.
    destruct (step_known_widget_le r b1 b c1 c env1 env ap1 ap ret1 ret exn1
                exn w1 w Hs0 Hc Hargs Hret Hbret Hexn Hbexn K1 K0)
      as (r1 & (Hs1 & He1 & Hk1) & Hw & Hbw).
    exists r1, w1, w, c1, c. split; [ reflexivity | split; [ reflexivity | ] ].
    split; [ | split; [ exact Hw | exact Hbw ] ].
    split; [ | split; [ exact He1 | cbn; exact Hk1 ] ].
    apply sim_add; [ exact Hs1 | ]. intros g [<- | []].
    pose proof (sim_keys _ _ _ _ _ _ _ Hs1) as Hk.
    split; [ apply fact_ok_here; cbn [rename_fact map_fact]; unfold closure;
             rewrite Hw, renamed_simple by exact Hk; left; reflexivity | ].
    intros n0 [<- | [<- | []]]; [ exact Hbw | unfold closure ].
    destruct (ap_callee ap); cbn; auto. }
  assert (Hck' := Hck).
  destruct (ap_call_kind ap1) as [id1 | | ids1] eqn:Ck1,
    (ap_call_kind ap) as [id | | ids] eqn:Ck; cbn in Hck; try contradiction.
  - (* Direct, Direct *)
    destruct (Known Known_arity_code_pointer)
      as (r1 & w1 & w & c1 & c & -> & -> & S1 & Hw & Hbw).
    destruct S1 as (Hs1 & He1 & Hk1).
    set (d1 := add_fact _ c1) in *. set (d := add_fact _ c) in *.
    assert (Hbw' : below (acc_next d1) w1) by exact Hbw.
    assert (Hcl : renamed r1 closure = closure)
      by (unfold closure; apply renamed_simple; exact (sim_keys _ _ _ _ _ _ _
        Hs1)).
    assert (Hbcl : below (acc_next d1) closure)
      by (unfold closure; destruct (ap_callee ap); cbn; auto).
    destruct Hck as [[<- Hok] | [Hpn Hin]].
    + assert (Step : ∀ b0, ∃ r2, stepped r1 d1 r2 (add_apply env1 id1 closure w1
      b0 d1)
                     (add_apply env id1 closure w b0 d))
        by (intros b0;
            exact (step_add_apply sol AP cds1 cds r1 d1 d env1 env id1
                     closure closure w1 w b0 Hs1 Hc Hcl Hbcl Hw Hbw' Hok)).
      destruct (env_should_preserve_direct_calls env);
        [ destruct (Step false) as (r2 & S2)
        | | destruct (Step true) as (r2 & S2) ].
      * exists r2. eapply stepped_trans; [ | exact S2 ].
        split; [ exact Hs1 | split; [ | rewrite <- Hb1; exact Hk1 ] ].
        rewrite <- Hb1. exact He1.
      * destruct (negb (among id1 (env_unit_code_ids env))).
        -- destruct (Step false) as (r2 & S2). exists r2.
           eapply stepped_trans; [ | exact S2 ].
           split; [ exact Hs1 | split; [ | rewrite <- Hb1; exact Hk1 ] ].
           rewrite <- Hb1. exact He1.
        -- exists r1. split; [ exact Hs1 | split; [ | rewrite <- Hb1; exact Hk1
          ] ].
           rewrite <- Hb1. exact He1.
      * exists r2. eapply stepped_trans; [ | exact S2 ].
        split; [ exact Hs1 | split; [ | rewrite <- Hb1; exact Hk1 ] ].
        rewrite <- Hb1. exact He1.
    + rewrite Hpn, Hin. cbn [negb]. exists r1.
      split; [ | split; [ rewrite <- Hb1; exact He1 | rewrite <- Hb1; exact Hk1
        ] ].
      destruct (negb (among id (env_unit_code_ids env)));
        [ exact (sim_grow _ _ _ _ _ _ _ _ Hs1 (grows_add_apply _ _ _ _ _ _))
        | exact Hs1 ].
  - (* Direct, known arity *)
    destruct Hck as [Hpn Hin]. rewrite Hpn, Hin. cbn [negb].
    destruct (Known Known_arity_code_pointer)
      as (r1 & w1 & w & c1 & c & -> & -> & S1 & Hw & Hbw).
    exists r1. destruct S1 as (Hs1 & He1 & Hk1).
    split; [ exact Hs1 | split; [ rewrite <- Hb1; exact He1 | rewrite <- Hb1;
      exact Hk1 ] ].
  - (* known arity, Direct *)
    destruct (Known Known_arity_code_pointer)
      as (r1 & w1 & w & c1 & c & -> & -> & S1 & Hw & Hbw).
    exists r1. destruct S1 as (Hs1 & He1 & Hk1).
    split; [ | split; [ rewrite <- Hb1; exact He1 | rewrite <- Hb1; exact Hk1 ]
      ].
    destruct (env_should_preserve_direct_calls env);
      try (destruct (negb (among id (env_unit_code_ids env))));
      first [ exact Hs1
            | exact (sim_grow _ _ _ _ _ _ _ _ Hs1 (grows_add_apply _ _ _ _ _ _))
              ].
  - (* known arity, known arity *)
    destruct (Known Known_arity_code_pointer)
      as (r1 & w1 & w & c1 & c & -> & -> & S1 & Hw & Hbw).
    exists r1. destruct S1 as (Hs1 & He1 & Hk1).
    split; [ exact Hs1 | split; [ rewrite <- Hb1; exact He1 | rewrite <- Hb1;
      exact Hk1 ] ].
Qed.

Lemma step_apply_le (K : list continuation) (masks : finite_map (list bool))
    (en : rebuild_env) (r : list (node * node)) (a1 a : acc)
    (env1 env : traverse_env) (ap ap1 : apply_expr) :
  sim r a1 a -> env_rel K masks r (acc_next a1) env1 env -> rconts en = masks ->
  ap_continuation ap ∈ K -> ap_exn_continuation ap ∈ K ->
  call_conts_kept masks ap = true ->
  ap_callee ap1 = ap_callee ap ->
  ap_call_kind ap1 <> Indirect_unknown_arity ->
  ap_continuation ap1 = ap_continuation ap ->
  ap_exn_continuation ap1 = ap_exn_continuation ap ->
  ap_return_arity ap1 = ap_return_arity ap ->
  ap_exn_extra_args ap1 = rebuild_exn_extra_args sol en ap ->
  Forall2 (arg_le AP) (ap_args ap1)
    (firstn (length (ap_args ap1)) (ap_args ap)) ->
  ck_rel cds1 cds (env_should_preserve_direct_calls env)
    (env_unit_code_ids env)
    (ap_call_kind ap1) (ap_call_kind ap) ->
  ∃ r', stepped r a1 r' (traverse_apply env1 ap1 a1) (traverse_apply env ap a).
Proof.
  intros Hs Henv Hen HkK HekK Hkept Hcal Hnu Hk Hek Hra Hex Hargs Hck.
  unfold call_conts_kept in Hkept. apply andb_true_iff in Hkept as [Hkr Hke].
  pose proof (exn_extra_simples_rebuilt sol en ap ap1 Hex) as Hxs.
  rewrite Hen in Hxs.
  unfold traverse_apply. rewrite Hk, Hek, Hra.
  set (k := ap_continuation ap) in *.
  set (ek := ap_exn_continuation ap) in *.
  set (n := length (unarize (ap_return_arity ap))).
  destruct (find_cont env1 k n a1) as [rs1 b1] eqn:K1.
  destruct (find_cont env k n a) as [rs b] eqn:K0.
  destruct (step_find_cont sol AP cds1 cds r a1 a b1 b env1 env k
              (lookup k masks) n n rs1 rs
              Hs (er_conts _ _ _ _ _ _ Henv k HkK) (fun _ => eq_refl) K1 K0)
    as (r1 & (Hs1 & He1 & Hk1) & Hps1).
  pose proof (sim_keys _ _ _ _ _ _ _ Hs1) as Hkeys1.
  assert (Hrs : map (renamed r1) rs1 = rs ∧ all_below (acc_next b1) rs1).
  { destruct (lookup k masks) as [mask | ] eqn:Lm; [ | exact Hps1 ].
    destruct Hps1 as (params & -> & ->). rewrite filter_kept_true by exact Hkr.
    split; [ apply map_renamed_variables; exact Hkeys1
           | apply all_below_variables ]. }
  destruct Hrs as [Hrs Hbrs].
  assert (Hcount : lookup ek masks = None ->
                   S (length (ap_exn_extra_args ap1))
                   = S (length (ap_exn_extra_args ap))).
  { intros Hn. rewrite Hex. unfold rebuild_exn_extra_args. rewrite Hen.
    unfold ek in Hn. rewrite Hn.
    rewrite length_map. reflexivity. }
  destruct (find_cont env1 ek (S (length (ap_exn_extra_args ap1))) b1)
    as [eps1 c1] eqn:X1.
  destruct (find_cont env ek (S (length (ap_exn_extra_args ap))) b)
    as [eps c] eqn:X0.
  destruct (step_find_cont sol AP cds1 cds r1 b1 b c1 c env1 env ek
              (lookup ek masks) _ _
              eps1 eps Hs1
              (er_conts _ _ _ _ _ _ (env_rel_ext _ _ _ _ _ _ _ _ He1 Hk1 Henv)
                 ek HekK)
              Hcount X1 X0)
    as (r2 & (Hs2 & He2 & Hk2) & Hps2).
  pose proof (sim_keys _ _ _ _ _ _ _ Hs2) as Hkeys2.
  set (xs := exn_extra_simples ap) in *.
  (* The exception argument. *)
  assert (Exn : ∃ r3 e1 d1 e d,
    match eps1 with
    | [] => fresh c1
    | exn_param :: extra_params =>
      (exn_param,
       add_facts
         (map (fun '(p, s) => Fact_alias p (node_of_simple s))
            (combine extra_params (exn_extra_simples ap1)))
         (note_simples (exn_extra_simples ap1) c1))
    end = (e1, d1)
    ∧ match eps with
      | [] => fresh c
      | exn_param :: extra_params =>
        (exn_param,
         add_facts
           (map (fun '(p, s) => Fact_alias p (node_of_simple s))
              (combine extra_params xs))
           (note_simples xs c))
      end = (e, d)
    ∧ stepped r2 c1 r3 d1 d ∧ renamed r3 e1 = e ∧ below (acc_next d1) e1).
  { destruct (lookup ek masks) as [mask | ] eqn:Lm.
    - destruct Hps2 as (params & -> & ->).
      destruct params as [ | p rest].
      + cbn [map filter_kept]. replace (filter_kept mask (@nil variable))
          with (@nil variable) by (destruct mask; reflexivity).
        cbn [map]. destruct (fresh c1) as [e1 d1] eqn:F1,
          (fresh c) as [e d] eqn:F0.
        destruct (step_fresh sol AP cds1 cds r2 c1 c d1 d e1 e Hs2 F1 F0)
          as (r3 & S3 & He & Hbe).
        exists r3, e1, d1, e, d. auto.
      + rewrite (filter_kept_head mask p rest Hke). cbn [map].
        eexists r2, (Node_variable p), _, (Node_variable p), _.
        split; [ reflexivity | split; [ reflexivity | ] ].
        split; [ | split; [ apply renamed_variable'; exact Hkeys2
                          | rewrite acc_next_add_facts,
                              acc_next_note_simples; cbn; exact I ] ].
        apply stepped_same; [ | rewrite acc_next_add_facts,
                                  acc_next_note_simples; lia ].
        rewrite Hxs. apply step_aliases; [ exact Hs2 | | | ].
        * apply pairs_filter_kept; [ exact Hkeys2 | ].
          intros s. apply rewrite_simple_le.
        * apply all_below_variables.
        * eapply incl_tran; [ apply symbols_sublist, filter_kept_incl | ].
          apply symbols_map_rewrite.
    - destruct Hps2 as [Hm Hb2].
      destruct eps1 as [ | p1 rest1]; subst eps; cbn [map].
      + destruct (fresh c1) as [e1 d1] eqn:F1, (fresh c) as [e d] eqn:F0.
        destruct (step_fresh sol AP cds1 cds r2 c1 c d1 d e1 e Hs2 F1 F0)
          as (r3 & S3 & He & Hbe).
        exists r3, e1, d1, e, d. auto.
      + eexists r2, p1, _, (renamed r2 p1), _.
        split; [ reflexivity | split; [ reflexivity | ] ].
        split; [ | split; [ reflexivity | ] ].
        * apply stepped_same; [ | rewrite acc_next_add_facts,
                                    acc_next_note_simples; lia ].
          rewrite Hxs. apply step_aliases; [ exact Hs2 | | | ].
          -- apply pairs_renamed. intros s. apply rewrite_simple_le.
          -- intros q Hq. apply Hb2. right. exact Hq.
          -- apply symbols_map_rewrite.
        * rewrite acc_next_add_facts, acc_next_note_simples.
          apply Hb2. left. reflexivity. }
  destruct Exn as (r3 & e1 & d1 & e & d & -> & -> & (Hs3 & He3 & Hk3) & Hre
                   & Hbe).
  assert (Ek : (acc_next a1 <= acc_next c1)%positive) by lia.
  destruct (step_call_kind_le r3 d1 d env1 env ap1 ap rs1 rs e1 e Hs3
              (er_code _ _ _ _ _ _ Henv) (er_pres _ _ _ _ _ _ Henv)
              (er_ucids _ _ _ _ _ _ Henv) Hcal Hnu Hargs) as (r4 & S4).
  - rewrite (map_renamed_ext r1 r3 (acc_next b1) rs1); [ | | exact Hbrs ].
    + rewrite <- Hrs. rewrite firstn_all2; [ reflexivity | ].
      rewrite length_map. lia.
    + exact (ext_trans r1 r2 r3 _ _ Hk2 He2 He3).
  - exact (all_below_mono _ _ _ (Pos.le_trans _ _ _ Hk2 Hk3) Hbrs).
  - exact Hre.
  - exact Hbe.
  - exact Hck.
  - exists r4. eapply stepped_trans; [ | exact S4 ].
    split; [ exact Hs3 | split; [ | lia ] ].
    apply (ext_trans r r1 r3 _ (acc_next b1) Hk1 He1).
    exact (ext_trans r1 r2 r3 _ _ Hk2 He2 He3).
Qed.

End CallsLe.

(* ======================================================================== *)
(* The arity of code that deletes its last parameters                       *)
(* ======================================================================== *)

(* The sizes [sizes1] of the groups of the first rebuilt unit against the
   sizes [sizes] of those of the unit, for [n1] parameters kept: each
   group is no larger, and one that is smaller holds every parameter kept
   from it on. *)
Fixpoint sizes_prefix (sizes1 sizes : list nat) (n1 : nat) : Prop :=
  match sizes1, sizes with
  | [], [] => True
  | s1 :: t1, s :: t =>
    (s1 <= s)%nat ∧ (s1 = s ∨ (n1 <= s1)%nat) ∧ sizes_prefix t1 t (n1 - s1)
  | _, _ => False
  end.

Lemma groups_prefix_sizes (f : node -> node) (sizes1 : list nat) :
  ∀ (sizes : list nat) (n1 : nat) (l1 l : list node),
    (length l1 <= n1)%nat -> sizes_prefix sizes1 sizes n1 ->
    map f l1 = firstn (length l1) l ->
    groups_prefix f (group_by_sizes sizes1 l1) (group_by_sizes sizes l).
Proof.
  induction sizes1 as [ | s1 t1 IH]; intros sizes n1 l1 l Hn Hp Hm;
    destruct sizes as [ | s t]; cbn [sizes_prefix] in Hp; try contradiction.
  - constructor.
  - destruct Hp as (Hle & Hor & Hp). cbn [group_by_sizes]. constructor.
    + rewrite <- firstn_map, Hm, firstn_firstn, length_firstn, firstn_firstn.
      f_equal. lia.
    + apply (IH t (n1 - s1)); [ rewrite length_skipn; lia | exact Hp | ].
      rewrite <- skipn_map, Hm, skipn_firstn_comm, length_skipn.
      destruct Hor as [<- | Hs]; [ reflexivity | ].
      replace (length l1 - s1)%nat with 0%nat by lia. reflexivity.
Qed.

Lemma groups_prefix_at_least_one (f : node -> node)
    (gs1 gs : list (list node)) :
  groups_prefix f gs1 gs ->
  groups_prefix f (at_least_one_group gs1) (at_least_one_group gs).
Proof.
  intros H. destruct H as [ | g1 g gs1' gs' Hhd Htl ].
  - constructor; [ reflexivity | constructor ].
  - constructor; [ exact Hhd | exact Htl ].
Qed.

Lemma kept_kinds_app (l l' : list param_decision) :
  kept_kinds (l ++ l') = kept_kinds l ++ kept_kinds l'.
Proof. unfold kept_kinds. apply flat_map_app. Qed.

Lemma kept_kinds_keep (ks : list flambda_kind) :
  kept_kinds (map Keep ks) = ks.
Proof.
  induction ks as [ | k ks IH]; [ reflexivity | ].
  cbn [map]. change (Keep k :: map Keep ks) with ([Keep k] ++ map Keep ks).
  rewrite kept_kinds_app, IH. reflexivity.
Qed.

Lemma kept_kinds_deleted (l : list param_decision) :
  (∀ d, d ∈ l -> d = Delete) -> kept_kinds l = [].
Proof.
  induction l as [ | d l IH]; intros H; [ reflexivity | ].
  change (d :: l) with ([d] ++ l). rewrite kept_kinds_app.
  rewrite (H d (or_introl eq_refl)), IH; [ reflexivity | ].
  intros d' Hd'. exact (H d' (or_intror Hd')).
Qed.

Lemma skipn_repeat' {A : Type} (x : A) (k : nat) :
  ∀ m, skipn k (repeat x m) = repeat x (m - k).
Proof.
  induction k as [ | k IH]; intros m; [ rewrite Nat.sub_0_r; reflexivity | ].
  destruct m as [ | m]; [ reflexivity | ]. cbn [repeat skipn]. apply IH.
Qed.

Lemma in_firstn_in {A : Type} (k : nat) (l : list A) (x : A) :
  x ∈ firstn k l -> x ∈ l.
Proof.
  intros H. rewrite <- (firstn_skipn k l). apply in_or_app. left. exact H.
Qed.

(* The decisions that keep the parameters [ks] and delete the [m] after
   them: the groups of the first rebuilt unit are as [sizes_prefix] says,
   and hold no more than the parameters kept. *)
Lemma kept_prefix_sizes (sizes : list nat) :
  ∀ (ks : list flambda_kind) (m : nat),
    sizes_prefix
      (map (fun ds => length (kept_kinds ds))
         (group_by_sizes sizes (map Keep ks ++ repeat Delete m)))
      sizes (length ks)
    ∧ (list_sum
         (map (fun ds => length (kept_kinds ds))
            (group_by_sizes sizes (map Keep ks ++ repeat Delete m)))
       <= length ks)%nat.
Proof.
  induction sizes as [ | s t IH]; intros ks m; [ split; [ exact I | ];
    cbn; lia | ].
  cbn [group_by_sizes map sizes_prefix list_sum].
  assert (Hk : length (kept_kinds (firstn s (map Keep ks ++ repeat Delete m)))
               = Nat.min s (length ks)).
  { rewrite firstn_app, kept_kinds_app, firstn_map, kept_kinds_keep,
      (kept_kinds_deleted (firstn _ (repeat Delete m))), app_nil_r,
      length_firstn by (intros d Hd; apply in_firstn_in in Hd;
                        exact (repeat_spec _ _ _ Hd)).
    reflexivity. }
  assert (Hs : skipn s (map Keep ks ++ repeat Delete m)
               = map Keep (skipn s ks)
                 ++ repeat Delete (m - (s - length ks))).
  { rewrite skipn_app, skipn_map, length_map, skipn_repeat'. reflexivity. }
  rewrite Hk, Hs.
  destruct (IH (skipn s ks) (m - (s - length ks))) as [Hp Hsum].
  rewrite length_skipn in Hp, Hsum.
  split; [ split; [ lia | split ] | ].
  - destruct (Nat.le_ge_cases s (length ks)); [ left | right ]; lia.
  - replace (length ks - Nat.min s (length ks))%nat
      with (length ks - s)%nat by lia.
    exact Hp.
  - unfold list_sum in *. cbn [fold_right]. lia.
Qed.

Lemma unarize_singletons (ks : list flambda_kind) :
  flat_map unarize_component (map Singleton ks) = ks.
Proof.
  induction ks as [ | k ks IH]; [ reflexivity | ]. cbn. rewrite IH.
  reflexivity.
Qed.

Lemma length_flat_map_sum {A B : Type} (g : A -> list B) (l : list A) :
  length (flat_map g l) = list_sum (map (fun x => length (g x)) l).
Proof.
  induction l as [ | x l IH]; [ reflexivity | ]. cbn [flat_map map list_sum].
  rewrite length_app, IH. reflexivity.
Qed.

Lemma sizes_prefix_sum (sizes1 : list nat) :
  ∀ (sizes : list nat) (n1 : nat),
    sizes_prefix sizes1 sizes n1 -> (list_sum sizes1 <= list_sum sizes)%nat.
Proof.
  induction sizes1 as [ | s1 t1 IH]; intros sizes n1 Hp;
    destruct sizes as [ | s t]; cbn [sizes_prefix list_sum] in *;
    try contradiction; [ lia | ].
  destruct Hp as (Hle & _ & Hp). specialize (IH t _ Hp).
  unfold list_sum in *. cbn [fold_right]. lia.
Qed.

(* Code [c1] whose arity is that of the code [c] with the parameters [ks]
   kept and the [m] after them deleted, as
   [changed_code_metadata] gives it, whose results are fewer, and which
   is not tupled, as [changed_code_metadata] makes it, against code [c]
   not tupled: [step_prepare_code_le] applies. *)
Lemma step_prepare_code_kept (sol : solution) (AP : node -> Prop)
    (X1 X : finite_map code_dep) (r : list (node * node)) (a1 a : acc)
    (id : code_id) (c1 c : code) (ks : list flambda_kind) (m : nat) :
  sim sol AP X1 X r a1 a ->
  code_is_tupled c1 = false -> code_is_tupled c = false ->
  code_params_arity c1
  = arity_of_grouped_decisions
      (group_by_parameter (code_params_arity c)
         (map Keep ks ++ repeat Delete m)) ->
  (length (code_result_kinds c1) <= length (code_result_kinds c))%nat ->
  ∃ r' b1 b cd1 cd,
    prepare_code id c1 a1 = add_code_dep id cd1 b1
    ∧ prepare_code id c a = add_code_dep id cd b
    ∧ stepped sol AP X1 X r a1 r' b1 b
    ∧ all_below (acc_next b1) (cd_nodes cd1) ∧ cd_le r' cd1 cd.
Proof.
  intros Hs Ht1 Ht Har Hres.
  set (pd := map Keep ks ++ repeat Delete m) in *.
  set (sizes := map (@length flambda_kind)
                  (unarize_per_parameter (code_params_arity c))).
  set (sizes1 := map (fun ds => length (kept_kinds ds))
                   (group_by_sizes sizes pd)).
  assert (Hper : map (@length flambda_kind)
                   (unarize_per_parameter (code_params_arity c1))
                 = sizes1).
  { rewrite Har. unfold unarize_per_parameter, arity_of_grouped_decisions,
      group_by_parameter, sizes1, sizes.
    rewrite !map_map. apply map_ext. intros ds. cbn [unarize_component].
    rewrite unarize_singletons. reflexivity. }
  assert (Hlen1 : length (code_params_kinds c1) = list_sum sizes1).
  { unfold code_params_kinds, unarize. rewrite length_flat_map_sum.
    rewrite <- Hper. unfold unarize_per_parameter. rewrite map_map.
    reflexivity. }
  assert (Hlen : length (code_params_kinds c) = list_sum sizes).
  { unfold code_params_kinds, unarize. rewrite length_flat_map_sum.
    unfold sizes, unarize_per_parameter. rewrite map_map. reflexivity. }
  destruct (kept_prefix_sizes sizes ks m) as [Hp Hsum].
  fold pd in Hp, Hsum. fold sizes1 in Hp, Hsum.
  apply (step_prepare_code_le sol AP X1 X r a1 a id c1 c Hs Ht1 Ht Hres).
  - rewrite Hlen1, Hlen. exact (sizes_prefix_sum _ _ _ Hp).
  - intros f l1 l Hl1 _ Hm. apply groups_prefix_at_least_one.
    unfold group_by_parameter. rewrite Hper.
    apply (groups_prefix_sizes f sizes1 sizes (length ks)); [ | exact Hp
                                                            | exact Hm ].
    rewrite Hl1, Hlen1. exact Hsum.
Qed.

(* ======================================================================== *)
(* The parameters of the body of code that deletes its last parameters      *)
(* ======================================================================== *)

(* The parameters that the decisions [map Keep ks ++ repeat Delete m]
   keep, of code with as many parameters, are the first [length ks]. *)
Lemma filter_kept_prefix {A : Type} (n1 m : nat) :
  ∀ l : list A, (length l <= n1 + m)%nat ->
    filter_kept (repeat true n1 ++ repeat false m) l = firstn n1 l.
Proof.
  induction n1 as [ | n1 IH]; intros l Hl.
  - cbn [repeat app]. revert m Hl. induction l as [ | x l IHl ]; intros m Hl;
      [ reflexivity | ].
    destruct m as [ | m]; cbn in Hl; [ lia | ].
    cbn [repeat filter_kept firstn]. apply (IHl m). lia.
  - destruct l as [ | x l]; [ reflexivity | ].
    cbn [repeat app filter_kept firstn]. f_equal. apply IH.
    cbn in Hl. lia.
Qed.

Lemma kept_mask (ks : list flambda_kind) (m : nat) :
  map is_kept (map Keep ks ++ repeat Delete m)
  = repeat true (length ks) ++ repeat false m.
Proof.
  rewrite map_app, map_map. f_equal.
  - induction ks as [ | k ks IH]; [ reflexivity | ].
    cbn [map repeat length]. f_equal. exact IH.
  - induction m as [ | m IH]; [ reflexivity | ].
    cbn [map repeat]. f_equal. exact IH.
Qed.

Lemma in_combine_map {A B : Type} (f : B -> B) :
  ∀ (l : list A) (l' : list B) (x : A) (y : B),
    (x, y) ∈ combine l l' -> (x, f y) ∈ combine l (map f l').
Proof.
  induction l as [ | a l IH]; intros l' x y H; [ destruct H | ].
  destruct l' as [ | b l']; [ destruct H | ].
  cbn [combine map] in *. destruct H as [H | H].
  - injection H as <- <-. left. reflexivity.
  - right. exact (IH l' x y H).
Qed.

(* The aliases of the parameters of the body of code: those of the first
   rebuilt unit, of the first parameters, renamed, are those of the unit.
   *)
Lemma step_code_params_le (sol : solution) (AP : node -> Prop)
    (X1 X : finite_map code_dep) (r : list (node * node)) (a1 a : acc)
    (my_closure : variable) (params : list variable) (n1 : nat)
    (cd1 cd : code_dep) :
  sim sol AP X1 X r a1 a -> cd_le r cd1 cd ->
  length (cd_params cd1) = n1 -> all_below (acc_next a1) (cd_nodes cd1) ->
  sim sol AP X1 X r
    (add_facts
       (Fact_alias (Node_variable my_closure) (cd_my_closure cd1)
        :: map (fun '(p, arg) => Fact_alias (Node_variable p) arg)
             (combine (firstn n1 params) (cd_params cd1)))
       a1)
    (add_facts
       (Fact_alias (Node_variable my_closure) (cd_my_closure cd)
        :: map (fun '(p, arg) => Fact_alias (Node_variable p) arg)
             (combine params (cd_params cd)))
       a).
Proof.
  intros Hs (Hp & Hm & _) Hn Hb.
  pose proof (sim_keys _ _ _ _ _ _ _ Hs) as Hk.
  apply (sim_add_in sol AP X1 X); [ exact Hs | ]. intros g [<- | Hg].
  - split.
    + left. cbn [rename_fact map_fact].
      rewrite renamed_variable' by exact Hk. rewrite Hm. reflexivity.
    + intros x Hx. cbn in Hx. destruct Hx as [<- | [<- | []]];
        [ exact I | ].
      apply Hb. unfold cd_nodes. apply in_or_app. right. left. reflexivity.
  - apply in_map_iff in Hg as ([p arg1] & <- & Hin). split.
    + right. apply in_map_iff. exists (p, renamed r arg1).
      cbn [rename_fact map_fact]. rewrite renamed_variable' by exact Hk.
      split; [ reflexivity | ].
      apply (in_firstn_in n1). rewrite combine_firstn, <- Hn, <- Hp, Hn.
      exact (in_combine_map (renamed r) _ _ _ _ Hin).
    + intros x Hx. cbn in Hx. destruct Hx as [<- | [<- | []]];
        [ exact I | ].
      apply Hb. unfold cd_nodes. apply in_or_app. left.
      exact (in_combine_r _ _ _ _ Hin).
Qed.

(* ======================================================================== *)
(* The code that the first rebuild changes                                  *)
(* ======================================================================== *)

Lemma kept_kinds_le (l : list param_decision) :
  (length (kept_kinds l) <= length l)%nat.
Proof.
  induction l as [ | d l IH]; [ reflexivity | ].
  change (d :: l) with ([d] ++ l). rewrite kept_kinds_app, !length_app.
  destruct d; cbn; lia.
Qed.

(* The code that the first rebuild gives code whose decisions keep the
   parameters [ks] and delete the [m] after them: the first parameters,
   and the metadata of [changed_code_metadata]. *)
Lemma rebuild_code_cc_kept (F : facts) (sol : solution)
    (cc : node -> bool) (cds : finite_map code_dep) (pdc : bool)
    (ucids : list code_id) (codes : finite_map code_metadata)
    (ff : positive) (id : code_id) (params : list variable)
    (mc : variable) (rk ek : continuation) (md : code_metadata)
    (body : expr) (ks : list flambda_kind) (m : nat)
    (rd : list param_decision) :
  code_calling_convention_change sol cc cds ucids id md
  = Changing_calling_convention (map Keep ks ++ repeat Delete m) rd ->
  ∃ body1,
    rebuild_code_cc F sol cc cds pdc ucids codes ff None id
      (Code params mc rk ek md body)
    = Code (filter_kept (repeat true (length ks) ++ repeat false m) params)
        mc rk ek
        (changed_code_metadata md (map Keep ks ++ repeat Delete m) rd)
        body1.
Proof.
  intros Hch. cbn [rebuild_code_cc]. rewrite Hch. cbn beta iota zeta.
  eexists. rewrite kept_mask. reflexivity.
Qed.

(* Both runs prepare code that the first rebuild changes, keeping its
   first parameters, the code not tupled: [step_prepare_code_le] applies to
   the code of the first rebuilt unit and to that of the unit. *)
Lemma step_prepare_code_rebuilt (sol0 : solution) (AP : node -> Prop)
    (X1 X : finite_map code_dep) (r : list (node * node)) (a1 a : acc)
    (F : facts) (sol : solution) (cc : node -> bool)
    (cds : finite_map code_dep) (pdc : bool) (ucids : list code_id)
    (codes : finite_map code_metadata) (ff : positive) (id : code_id)
    (params : list variable) (mc : variable) (rk ek : continuation)
    (md : code_metadata) (body : expr) (ks : list flambda_kind) (m : nat)
    (rd : list param_decision) :
  sim sol0 AP X1 X r a1 a ->
  code_calling_convention_change sol cc cds ucids id md
  = Changing_calling_convention (map Keep ks ++ repeat Delete m) rd ->
  cm_is_tupled md = false ->
  ∃ r' b1 b cd1 cd,
    prepare_code id
      (rebuild_code_cc F sol cc cds pdc ucids codes ff None id
         (Code params mc rk ek md body)) a1
    = add_code_dep id cd1 b1
    ∧ prepare_code id (Code params mc rk ek md body) a = add_code_dep id cd b
    ∧ stepped sol0 AP X1 X r a1 r' b1 b
    ∧ all_below (acc_next b1) (cd_nodes cd1) ∧ cd_le r' cd1 cd.
Proof.
  intros Hs Hch Ht.
  assert (Hres : (length (kept_kinds rd)
                  <= length (unarize (cm_result_arity md)))%nat).
  { unfold code_calling_convention_change in Hch.
    destruct (cannot_change_calling_convention cc ucids id);
      [ discriminate Hch | ].
    destruct (lookup id cds) as [cd | ]; [ | discriminate Hch ].
    injection Hch as _ <-. eapply Nat.le_trans; [ apply kept_kinds_le | ].
    unfold decisions_of. rewrite length_map, length_combine. lia. }
  destruct (rebuild_code_cc_kept F sol cc cds pdc ucids codes ff id params
              mc rk ek md body ks m rd Hch) as [body1 ->].
  apply (step_prepare_code_kept sol0 AP X1 X r a1 a id _ _ ks m Hs);
    [ reflexivity | exact Ht | reflexivity | ].
  unfold code_result_kinds, code_result_arity, unarize.
  cbn [changed_code_metadata cm_result_arity arity_of_decisions flat_map
       unarize_component].
  rewrite unarize_singletons, app_nil_r. exact Hres.
Qed.
